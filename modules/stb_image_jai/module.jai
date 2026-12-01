// stb_image_jai — Jai port of stb_image.h v2.34 (public domain / MIT, see end of file)
// Original C library by Sean Barrett and contributors: http://nothings.org/stb
//
//    no warranty implied; use at your own risk
//
// Supported formats (same as the C version):
//      JPEG baseline & progressive (12 bpc/arithmetic not supported, same as stock IJG lib)
//      PNG 1/2/4/8/16-bit-per-channel
//      TGA (not sure what subset, if a subset)
//      BMP non-1bpp, non-RLE
//      PSD (composited view only, no extra channels, 8/16 bit-per-channel)
//      GIF (*comp always reports as 4-channel)
//      HDR (radiance rgbE format)
//      PNM (PPM and PGM binary only)
//   (PIC support was removed from the C library in 2.34.)
//
// Notes on the port
// -----------------
//   * Names are identical to the C version (stbi_load, stbi_load_from_memory, stbi_info2, ...).
//   * C int -> s32, unsigned -> u32, stbi_uc -> u8, stbi_us -> u16, size_t -> s64.
//     There are NO implicit 64->32 bit conversions anywhere: every narrowing is an explicit cast.
//   * Filenames are Jai strings. stbi_load(filename) reads the whole file with
//     read_entire_file() and decodes it from memory. The C-only "FILE *" variants
//     (stbi_load_from_file, stbi_info_from_file, ...) are not provided; use the
//     callback API for streaming.
//   * stbi_failure_reason() returns a string.
//   * SIMD (SSE2/NEON) code paths are not ported; the plain C paths are used.
//   * "Thread-local" settings (the *_thread setters) are plain globals.
//   * The memory allocator is Basic's alloc/free (see stbi__malloc / stbi__free below).
//   * Compile-time options are module parameters:
//         #import "stb_image_jai"(STBI_MAX_DIMENSIONS = 1 << 24, STBI_FAILURE_USERMSG = false);
//
// Basic usage (see the original stb_image.h header for the full documentation):
//    x, y, n: s32;
//    data := stbi_load("image.png", *x, *y, *n, 0);
//    // ... process data if not null ...
//    // ... x = width, y = height, n = # 8-bit components per pixel ...
//    // ... replace '0' with '1'..'4' to force that many components per pixel
//    // ... but 'n' will always be the number that it would have been if you said 0
//    stbi_image_free(data);
//
// An output image with N components has the following components interleaved
// in this order in each pixel:
//
//     N=#comp     components
//       1           grey
//       2           grey, alpha
//       3           red, green, blue
//       4           red, green, blue, alpha

#module_parameters(STBI_MAX_DIMENSIONS := 1 << 24, STBI_FAILURE_USERMSG := false);

#import "Basic";
#import "Math";
#import "File";

#scope_export

STBI_VERSION :: 1;

// only used for desired_channels
STBI_default    :: 0;
STBI_grey       :: 1;
STBI_grey_alpha :: 2;
STBI_rgb        :: 3;
STBI_rgb_alpha  :: 4;

// image type (stbi_info_res.type)
STBI_type_unsupported :: 0;
STBI_type_jpeg        :: 1;
STBI_type_png         :: 2;
STBI_type_gif         :: 3;
STBI_type_bmp         :: 4;
STBI_type_psd         :: 5;
STBI_type_pnm         :: 6;
STBI_type_hdr         :: 7;
STBI_type_tga         :: 8;

stbi_uc :: u8;
stbi_us :: u16;

// I/O callbacks
stbi_io_callbacks :: struct {
    read: (user: *void, data: *u8, size: s32) -> s32; // fill 'data' with 'size' bytes.  return number of bytes actually read
    skip: (user: *void, n: s32);                      // skip the next 'n' bytes, or 'unget' the last -n bytes if negative
    eof:  (user: *void) -> s32;                       // returns nonzero if we are at end of file/data
}

// get image dimensions, components, etc without fully decoding (new api)
stbi_info_res :: struct {
    type: s32; // STBI_type_*; if this is STBI_type_unsupported (0), the other fields are meaningless

    x: s32;
    y: s32;
    comp: s32;

    is_16_bit: s32;
    is_hdr: s32;
    is_iphone_png: s32;
}

#scope_module

///////////////////////////////////////////////
//
//  stbi__context struct and start_xxx functions

// stbi__context structure is our basic context used by all images, so it
// contains all the IO context, plus some basic image information
stbi__context :: struct {
    img_x, img_y: u32;
    img_n, img_out_n: s32;

    io: stbi_io_callbacks;
    io_user_data: *void;

    read_from_callbacks: s32;
    buflen: s32;
    buffer_start: [128] u8;
    callback_already_read: s32;

    img_buffer, img_buffer_end: *u8;
    img_buffer_original, img_buffer_original_end: *u8;
}

STBI_ORDER_RGB :: 0;
STBI_ORDER_BGR :: 1;

stbi__result_info :: struct {
    bits_per_channel: s32;
    num_channels: s32;
    channel_order: s32;
}

STBI__SCAN_load   :: 0;
STBI__SCAN_type   :: 1;
STBI__SCAN_header :: 2;

STBI__INT_MAX  : s32 : 0x7fffffff;
STBI__INT_MIN  : s32 : -2147483648;
STBI__SHRT_MAX : s32 : 32767;
STBI__SHRT_MIN : s32 : -32768;

// bool -> 0/1 as s32
stbi__b2i :: inline (b: bool) -> s32 {
    if b return 1;
    return 0;
}

// byte distance between two pointers (end - start), as s32
stbi__ptrdiff :: inline (end: *u8, start: *u8) -> s32 {
    return cast(s32) (cast(s64) end - cast(s64) start);
}

// initialize a memory-decode context
stbi__start_mem :: (s: *stbi__context, buffer: *u8, len: s32) {
    s.io.read = null;
    s.read_from_callbacks = 0;
    s.callback_already_read = 0;
    s.img_buffer = buffer;
    s.img_buffer_original = buffer;
    s.img_buffer_end = buffer + len;
    s.img_buffer_original_end = buffer + len;
}

// initialize a callback-based context
stbi__start_callbacks :: (s: *stbi__context, c: *stbi_io_callbacks, user: *void) {
    s.io = c.*;
    s.io_user_data = user;
    s.buflen = cast(s32) s.buffer_start.count;
    s.read_from_callbacks = 1;
    s.callback_already_read = 0;
    s.img_buffer = s.buffer_start.data;
    s.img_buffer_original = s.buffer_start.data;
    stbi__refill_buffer(s);
    s.img_buffer_original_end = s.img_buffer_end;
}

stbi__stop :: (s: *stbi__context) {
    if s.img_buffer != s.img_buffer_end && s.io.read != null && s.io.skip != null {
        // there are remaining characters in the IO buffer, skip back to the actual position we finished at
        s.io.skip(s.io_user_data, -stbi__ptrdiff(s.img_buffer_end, s.img_buffer));
    }
}

stbi__rewind :: (s: *stbi__context) {
    // conceptually rewind SHOULD rewind to the beginning of the stream,
    // but we just rewind to the beginning of the initial buffer, because
    // we only use it after doing 'test', which only ever looks at at most 92 bytes
    s.img_buffer = s.img_buffer_original;
    s.img_buffer_end = s.img_buffer_original_end;
}

//////////////////////////////////////////////////////////////////////////////
//
// failure reason, memory, size checks

stbi__g_failure_reason: string;

#scope_export

// get a VERY brief reason for failure
stbi_failure_reason :: () -> string {
    return stbi__g_failure_reason;
}

#scope_module

// stbi__err - error
// stbi__errpf - error returning pointer to float
// stbi__errpuc - error returning pointer to unsigned char
stbi__err :: (x: string, y: string) -> s32 {
    #if STBI_FAILURE_USERMSG {
        stbi__g_failure_reason = y;
    } else {
        stbi__g_failure_reason = x;
    }
    return 0;
}

stbi__errpuc :: (x: string, y: string) -> *u8 {
    stbi__err(x, y);
    return null;
}

stbi__errpf :: (x: string, y: string) -> *float {
    stbi__err(x, y);
    return null;
}

// STBI_MALLOC / STBI_FREE / STBI_REALLOC_SIZED: edit these to use your own allocator.
stbi__malloc :: (size: s64) -> *void {
    return alloc(size);
}

stbi__free :: (p: *void) {
    if p != null { free(p); }
}

stbi__realloc_sized :: (p: *void, oldsz: s64, newsz: s64) -> *void {
    if p == null return stbi__malloc(newsz);
    q := stbi__malloc(newsz);
    if q == null return null; // like realloc: on failure the old block stays valid
    copy: s64 = oldsz;
    if newsz < copy { copy = newsz; }
    memcpy(q, p, copy);
    stbi__free(p);
    return q;
}

// stb_image uses ints pervasively, including for offset calculations.
// therefore the largest decoded image size we can support with the
// current code, even on 64-bit targets, is INT_MAX. this is not a
// significant limitation for the intended use case.
//
// we do, however, need to make sure our size calculations don't
// overflow. hence a few helper functions for size calculations that
// multiply integers together, making sure that they're non-negative
// and no overflow occurs.

// return true if the sum is valid, false on overflow.
// negative terms are considered invalid.
stbi__addsizes_valid :: (a: s32, b: s32) -> bool {
    if b < 0 return false;
    // now 0 <= b <= INT_MAX, hence also
    // 0 <= INT_MAX - b <= INTMAX.
    // And "a + b <= INT_MAX" (which might overflow) is the
    // same as a <= INT_MAX - b (no overflow)
    return a <= STBI__INT_MAX - b;
}

// returns true if the product is valid, false on overflow.
// negative factors are considered invalid.
stbi__mul2sizes_valid :: (a: s32, b: s32) -> bool {
    if a < 0 || b < 0 return false;
    if b == 0 return true; // mul-by-0 is always safe
    // portable way to check for no overflows in a*b
    return a <= STBI__INT_MAX / b;
}

// returns true if "a*b + add" has no negative terms/factors and doesn't overflow
stbi__mad2sizes_valid :: (a: s32, b: s32, add: s32) -> bool {
    return stbi__mul2sizes_valid(a, b) && stbi__addsizes_valid(a*b, add);
}

// returns true if "a*b*c + add" has no negative terms/factors and doesn't overflow
stbi__mad3sizes_valid :: (a: s32, b: s32, c: s32, add: s32) -> bool {
    return stbi__mul2sizes_valid(a, b) && stbi__mul2sizes_valid(a*b, c) &&
           stbi__addsizes_valid(a*b*c, add);
}

// returns true if "a*b*c*d + add" has no negative terms/factors and doesn't overflow
stbi__mad4sizes_valid :: (a: s32, b: s32, c: s32, d: s32, add: s32) -> bool {
    return stbi__mul2sizes_valid(a, b) && stbi__mul2sizes_valid(a*b, c) &&
           stbi__mul2sizes_valid(a*b*c, d) && stbi__addsizes_valid(a*b*c*d, add);
}

// mallocs with size overflow checking
stbi__malloc_mad2 :: (a: s32, b: s32, add: s32) -> *void {
    if !stbi__mad2sizes_valid(a, b, add) return null;
    return stbi__malloc(cast(s64) (a*b + add));
}

stbi__malloc_mad3 :: (a: s32, b: s32, c: s32, add: s32) -> *void {
    if !stbi__mad3sizes_valid(a, b, c, add) return null;
    return stbi__malloc(cast(s64) (a*b*c + add));
}

stbi__malloc_mad4 :: (a: s32, b: s32, c: s32, d: s32, add: s32) -> *void {
    if !stbi__mad4sizes_valid(a, b, c, d, add) return null;
    return stbi__malloc(cast(s64) (a*b*c*d + add));
}

// returns true if the sum of two signed ints is valid (between -2^31 and 2^31-1 inclusive), false on overflow.
stbi__addints_valid :: (a: s32, b: s32) -> bool {
    if (a >= 0) != (b >= 0) return true; // a and b have different signs, so no overflow
    if a < 0 && b < 0 return a >= STBI__INT_MIN - b; // same as a + b >= INT_MIN; INT_MIN - b cannot overflow since b < 0.
    return a <= STBI__INT_MAX - b;
}

// returns true if the product of two ints fits in a signed short, false on overflow.
stbi__mul2shorts_valid :: (a: s32, b: s32) -> bool {
    if b == 0 || b == -1 return true; // multiplication by 0 is always 0; check for -1 so SHRT_MIN/b doesn't overflow
    if (a >= 0) == (b >= 0) return a <= STBI__SHRT_MAX / b; // product is positive, so similar to mul2sizes_valid
    if b < 0 return a <= STBI__SHRT_MIN / b; // same as a * b >= SHRT_MIN
    return a >= STBI__SHRT_MIN / b;
}

// math helpers (C's pow / ldexp)
stbi__pow :: inline (x: float64, y: float64) -> float64 {
    return pow(x, y);
}

stbi__ldexp :: (x: float64, e: s32) -> float64 {
    return x * pow(2.0, cast(float64) e);
}

#scope_export

// free the loaded image -- this is just free()
stbi_image_free :: (retval_from_stbi_load: *void) {
    stbi__free(retval_from_stbi_load);
}

#scope_module

stbi__vertically_flip_on_load_global: s32 = 0;
stbi__vertically_flip_on_load_local:  s32 = 0;
stbi__vertically_flip_on_load_set:    s32 = 0;

// (the C macro stbi__vertically_flip_on_load)
stbi__vertically_flip_on_load :: () -> bool {
    if stbi__vertically_flip_on_load_set != 0 return stbi__vertically_flip_on_load_local != 0;
    return stbi__vertically_flip_on_load_global != 0;
}

#scope_export

// flip the image vertically, so the first pixel in the output array is the bottom left
stbi_set_flip_vertically_on_load :: (flag_true_if_should_flip: s32) {
    stbi__vertically_flip_on_load_global = flag_true_if_should_flip;
}

// as above, but only applies to images loaded on the thread that calls the function
// (in this port it is a plain global that overrides the setting above once called)
stbi_set_flip_vertically_on_load_thread :: (flag_true_if_should_flip: s32) {
    stbi__vertically_flip_on_load_local = flag_true_if_should_flip;
    stbi__vertically_flip_on_load_set = 1;
}

#scope_module

stbi__load_main :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info, bpc: s32) -> *void {
    memset(ri, 0, size_of(stbi__result_info)); // make sure it's initialized if we add new fields
    ri.bits_per_channel = 8; // default is 8 so most paths don't have to be changed
    ri.channel_order = STBI_ORDER_RGB; // all current input & output are this, but this is here so we can add BGR order
    ri.num_channels = 0;

    if req_comp < 0 || req_comp > 4 return stbi__errpuc("bad req_comp", "Invalid value for required components");

    // test the formats with a very explicit header first (at least a FOURCC
    // or distinctive magic number first)
    if stbi__png_test(s) != 0 return stbi__png_load(s, x, y, comp, req_comp, ri);
    if stbi__bmp_test(s) != 0 return stbi__bmp_load(s, x, y, comp, req_comp, ri);
    if stbi__gif_test(s) != 0 return stbi__gif_load(s, x, y, comp, req_comp, ri);
    if stbi__psd_test(s) != 0 return stbi__psd_load(s, x, y, comp, req_comp, ri, bpc);

    // then the formats that can end up attempting to load with just 1 or 2
    // bytes matching expectations; these are prone to false positives, so
    // try them later
    if stbi__jpeg_test(s) != 0 return stbi__jpeg_load(s, x, y, comp, req_comp, ri);
    if stbi__pnm_test(s) != 0 return stbi__pnm_load(s, x, y, comp, req_comp, ri);

    if stbi__hdr_test(s) != 0 {
        hdr := stbi__hdr_load(s, x, y, comp, req_comp, ri);
        channels: s32 = req_comp;
        if channels == 0 { channels = comp.*; }
        return stbi__hdr_to_ldr(hdr, x.*, y.*, channels);
    }

    // test tga last because it's a crappy test!
    if stbi__tga_test(s) != 0 return stbi__tga_load(s, x, y, comp, req_comp, ri);

    return stbi__errpuc("unknown image type", "Image not of any known type, or corrupt");
}

stbi__convert_16_to_8 :: (orig: *u16, w: s32, h: s32, channels: s32) -> *u8 {
    if !stbi__mad3sizes_valid(w, h, channels, 0) return stbi__errpuc("too large", "Image too large to convert");

    img_len: s32 = w * h * channels;
    reduced := cast(*u8) stbi__malloc(cast(s64) img_len);
    if reduced == null {
        stbi__free(orig);
        return stbi__errpuc("outofmem", "Out of memory");
    }

    i: s32 = 0;
    while i < img_len {
        reduced[i] = cast(u8) ((orig[i] >> 8) & 0xFF); // top half of each byte is sufficient approx of 16->8 bit scaling
        i += 1;
    }

    stbi__free(orig);
    return reduced;
}

stbi__convert_8_to_16 :: (orig: *u8, w: s32, h: s32, channels: s32) -> *u16 {
    if !stbi__mad4sizes_valid(w, h, channels, 2, 0) return cast(*u16) stbi__errpuc("too large", "Image too large to convert");

    img_len: s32 = w * h * channels;
    enlarged := cast(*u16) stbi__malloc(cast(s64) img_len * 2);
    if enlarged == null {
        stbi__free(orig);
        return cast(*u16) stbi__errpuc("outofmem", "Out of memory");
    }

    i: s32 = 0;
    while i < img_len {
        v := cast(u16) orig[i];
        enlarged[i] = (v << 8) + v; // replicate to high and low byte, maps 0->0, 255->0xffff
        i += 1;
    }

    stbi__free(orig);
    return enlarged;
}

stbi__vertical_flip :: (image: *void, w: s32, h: s32, bytes_per_pixel: s32) {
    bytes_per_row: s64 = cast(s64) w * cast(s64) bytes_per_pixel;
    temp: [2048] u8 = ---;
    bytes := cast(*u8) image;

    row: s32 = 0;
    while row < (h >> 1) {
        row0 := bytes + cast(s64) row * bytes_per_row;
        row1 := bytes + cast(s64) (h - row - 1) * bytes_per_row;
        // swap row0 with row1
        bytes_left: s64 = bytes_per_row;
        while bytes_left != 0 {
            bytes_copy: s64 = bytes_left;
            if bytes_copy > temp.count { bytes_copy = temp.count; }
            memcpy(temp.data, row0, bytes_copy);
            memcpy(row0, row1, bytes_copy);
            memcpy(row1, temp.data, bytes_copy);
            row0 += bytes_copy;
            row1 += bytes_copy;
            bytes_left -= bytes_copy;
        }
        row += 1;
    }
}

stbi__load_and_postprocess_8bit :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32) -> *u8 {
    ri: stbi__result_info;
    result := stbi__load_main(s, x, y, comp, req_comp, *ri, 8);

    if result == null return null;

    // it is the responsibility of the loaders to make sure we get either 8 or 16 bit.
    assert(ri.bits_per_channel == 8 || ri.bits_per_channel == 16);

    channels: s32 = req_comp;
    if channels == 0 { channels = comp.*; }

    if ri.bits_per_channel != 8 {
        result = stbi__convert_16_to_8(cast(*u16) result, x.*, y.*, channels);
        ri.bits_per_channel = 8;
    }

    // @TODO: move stbi__convert_format to here

    if stbi__vertically_flip_on_load() && result != null {
        stbi__vertical_flip(result, x.*, y.*, channels * cast(s32) size_of(u8));
    }

    return cast(*u8) result;
}

stbi__load_and_postprocess_16bit :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32) -> *u16 {
    ri: stbi__result_info;
    result := stbi__load_main(s, x, y, comp, req_comp, *ri, 16);

    if result == null return null;

    // it is the responsibility of the loaders to make sure we get either 8 or 16 bit.
    assert(ri.bits_per_channel == 8 || ri.bits_per_channel == 16);

    channels: s32 = req_comp;
    if channels == 0 { channels = comp.*; }

    if ri.bits_per_channel != 16 {
        result = stbi__convert_8_to_16(cast(*u8) result, x.*, y.*, channels);
        ri.bits_per_channel = 16;
    }

    // @TODO: move stbi__convert_format16 to here
    // @TODO: special case RGB-to-Y (and RGBA-to-YA) for 8-bit-to-16-bit case to keep more precision

    if stbi__vertically_flip_on_load() && result != null {
        stbi__vertical_flip(result, x.*, y.*, channels * cast(s32) size_of(u16));
    }

    return cast(*u16) result;
}

stbi__float_postprocess :: (result: *float, x: *s32, y: *s32, comp: *s32, req_comp: s32) {
    if stbi__vertically_flip_on_load() && result != null {
        channels: s32 = req_comp;
        if channels == 0 { channels = comp.*; }
        stbi__vertical_flip(result, x.*, y.*, channels * cast(s32) size_of(float));
    }
}

// Reads a whole file for the filename-based API. Fails for files that don't fit in an s32 length
// (the C library uses int lengths everywhere too).
stbi__read_file :: (filename: string) -> string, bool {
    data, ok := read_entire_file(filename);
    if !ok return "", false;
    if data.count > STBI__INT_MAX {
        free(data.data);
        return "", false;
    }
    return data, true;
}

#scope_export

////////////////////////////////////
//
// 8-bits-per-channel interface
//

stbi_load_from_memory :: (buffer: *u8, len: s32, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u8 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__load_and_postprocess_8bit(*s, x, y, channels_in_file, desired_channels);
}

stbi_load_from_callbacks :: (clbk: *stbi_io_callbacks, user: *void, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u8 {
    s: stbi__context;
    stbi__start_callbacks(*s, clbk, user);
    result := stbi__load_and_postprocess_8bit(*s, x, y, channels_in_file, desired_channels);
    stbi__stop(*s);
    return result;
}

stbi_load :: (filename: string, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u8 {
    data, ok := stbi__read_file(filename);
    if !ok return stbi__errpuc("can't fopen", "Unable to open file");
    result := stbi_load_from_memory(data.data, cast(s32) data.count, x, y, channels_in_file, desired_channels);
    if data.data != null { free(data.data); }
    return result;
}

stbi_load_gif_from_memory :: (buffer: *u8, len: s32, delays: **s32, x: *s32, y: *s32, z: *s32, comp: *s32, req_comp: s32) -> *u8 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);

    if req_comp < 0 || req_comp > 4 return stbi__errpuc("bad req_comp", "Invalid number of required components");

    return cast(*u8) stbi__load_gif_main(*s, delays, x, y, z, comp, req_comp);
}

////////////////////////////////////
//
// 16-bits-per-channel interface
//

stbi_load_16_from_memory :: (buffer: *u8, len: s32, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u16 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__load_and_postprocess_16bit(*s, x, y, channels_in_file, desired_channels);
}

stbi_load_16_from_callbacks :: (clbk: *stbi_io_callbacks, user: *void, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u16 {
    s: stbi__context;
    stbi__start_callbacks(*s, clbk, user);
    result := stbi__load_and_postprocess_16bit(*s, x, y, channels_in_file, desired_channels);
    stbi__stop(*s);
    return result;
}

stbi_load_16 :: (filename: string, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *u16 {
    data, ok := stbi__read_file(filename);
    if !ok return cast(*u16) stbi__errpuc("can't fopen", "Unable to open file");
    result := stbi_load_16_from_memory(data.data, cast(s32) data.count, x, y, channels_in_file, desired_channels);
    if data.data != null { free(data.data); }
    return result;
}

////////////////////////////////////
//
// float-per-channel interface
//

#scope_module

stbi__loadf_main :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32) -> *float {
    if stbi__hdr_test(s) != 0 {
        ri: stbi__result_info;
        hdr_data := stbi__hdr_load(s, x, y, comp, req_comp, *ri);
        if hdr_data != null {
            stbi__float_postprocess(hdr_data, x, y, comp, req_comp);
        }
        return hdr_data;
    }
    data := stbi__load_and_postprocess_8bit(s, x, y, comp, req_comp);
    if data != null {
        channels: s32 = req_comp;
        if channels == 0 { channels = comp.*; }
        return stbi__ldr_to_hdr(data, x.*, y.*, channels);
    }
    return stbi__errpf("unknown image type", "Image not of any known type, or corrupt");
}

#scope_export

stbi_loadf_from_memory :: (buffer: *u8, len: s32, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *float {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__loadf_main(*s, x, y, channels_in_file, desired_channels);
}

stbi_loadf_from_callbacks :: (clbk: *stbi_io_callbacks, user: *void, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *float {
    s: stbi__context;
    stbi__start_callbacks(*s, clbk, user);
    result := stbi__loadf_main(*s, x, y, channels_in_file, desired_channels);
    stbi__stop(*s);
    return result;
}

stbi_loadf :: (filename: string, x: *s32, y: *s32, channels_in_file: *s32, desired_channels: s32) -> *float {
    data, ok := stbi__read_file(filename);
    if !ok return stbi__errpf("can't fopen", "Unable to open file");
    result := stbi_loadf_from_memory(data.data, cast(s32) data.count, x, y, channels_in_file, desired_channels);
    if data.data != null { free(data.data); }
    return result;
}

// these is-hdr-or-not is defined independent of whether STBI_NO_LINEAR is
// defined, for API simplicity

stbi_is_hdr_from_memory :: (buffer: *u8, len: s32) -> s32 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__hdr_test(*s);
}

stbi_is_hdr_from_callbacks :: (clbk: *stbi_io_callbacks, user: *void) -> s32 {
    s: stbi__context;
    stbi__start_callbacks(*s, clbk, user);
    result := stbi__hdr_test(*s);
    stbi__stop(*s);
    return result;
}

stbi_is_hdr :: (filename: string) -> s32 {
    data, ok := stbi__read_file(filename);
    if !ok return 0;
    result := stbi_is_hdr_from_memory(data.data, cast(s32) data.count);
    if data.data != null { free(data.data); }
    return result;
}

#scope_module

stbi__l2h_gamma: float = 2.2;
stbi__l2h_scale: float = 1.0;

stbi__h2l_gamma_i: float = 1.0 / 2.2;
stbi__h2l_scale_i: float = 1.0;

#scope_export

stbi_ldr_to_hdr_gamma :: (gamma: float) { stbi__l2h_gamma = gamma; }
stbi_ldr_to_hdr_scale :: (scale: float) { stbi__l2h_scale = scale; }

stbi_hdr_to_ldr_gamma :: (gamma: float) { stbi__h2l_gamma_i = 1 / gamma; }
stbi_hdr_to_ldr_scale :: (scale: float) { stbi__h2l_scale_i = 1 / scale; }

//////////////////////////////////////////////////////////////////////////////
//
// Common code used by all image loaders
//

#scope_module

stbi__refill_buffer :: (s: *stbi__context) {
    n: s32 = s.io.read(s.io_user_data, s.buffer_start.data, s.buflen);
    s.callback_already_read += stbi__ptrdiff(s.img_buffer, s.img_buffer_original);
    if n == 0 {
        // at end of file, treat same as if from memory, but need to handle case
        // where s.img_buffer isn't pointing to safe memory, e.g. 0-byte file
        s.read_from_callbacks = 0;
        s.img_buffer = s.buffer_start.data;
        s.img_buffer_end = s.buffer_start.data + 1;
        s.img_buffer.* = 0;
    } else {
        s.img_buffer = s.buffer_start.data;
        s.img_buffer_end = s.buffer_start.data + n;
    }
}

stbi__get8 :: inline (s: *stbi__context) -> u8 {
    if s.img_buffer < s.img_buffer_end {
        v := s.img_buffer.*;
        s.img_buffer += 1;
        return v;
    }
    if s.read_from_callbacks != 0 {
        stbi__refill_buffer(s);
        v := s.img_buffer.*;
        s.img_buffer += 1;
        return v;
    }
    return 0;
}

stbi__at_eof :: inline (s: *stbi__context) -> s32 {
    if s.io.read != null {
        if s.io.eof(s.io_user_data) == 0 return 0;
        // if feof() is true, check if buffer = end
        // special case: we've only got the special 0 character at the end
        if s.read_from_callbacks == 0 return 1;
    }

    return stbi__b2i(s.img_buffer >= s.img_buffer_end);
}

stbi__skip :: (s: *stbi__context, n: s32) {
    if n == 0 return;  // already there!
    if n < 0 {
        s.img_buffer = s.img_buffer_end;
        return;
    }
    if s.io.read != null {
        blen: s32 = stbi__ptrdiff(s.img_buffer_end, s.img_buffer);
        if blen < n {
            s.img_buffer = s.img_buffer_end;
            s.io.skip(s.io_user_data, n - blen);
            return;
        }
    }
    s.img_buffer += n;
}

stbi__getn :: (s: *stbi__context, buffer: *u8, n: s32) -> s32 {
    if n <= 0 return 1;
    if s.io.read != null {
        blen: s32 = stbi__ptrdiff(s.img_buffer_end, s.img_buffer);
        if blen < n {
            memcpy(buffer, s.img_buffer, blen);

            count: s32 = s.io.read(s.io_user_data, buffer + blen, n - blen);
            res: s32 = stbi__b2i(count == n - blen);
            s.img_buffer = s.img_buffer_end;
            return res;
        }
    }

    if cast(s64) n <= cast(s64) s.img_buffer_end - cast(s64) s.img_buffer {
        memcpy(buffer, s.img_buffer, n);
        s.img_buffer += n;
        return 1;
    } else {
        return 0;
    }
}

stbi__get16be :: (s: *stbi__context) -> s32 {
    z: s32 = cast(s32) stbi__get8(s);
    return (z << 8) + cast(s32) stbi__get8(s);
}

stbi__get32be :: (s: *stbi__context) -> u32 {
    z: u32 = cast(u32) stbi__get16be(s);
    return (z << 16) + cast(u32) stbi__get16be(s);
}

stbi__get16le :: (s: *stbi__context) -> s32 {
    z: s32 = cast(s32) stbi__get8(s);
    return z + ((cast(s32) stbi__get8(s)) << 8);
}

stbi__get32le :: (s: *stbi__context) -> u32 {
    z: u32 = cast(u32) stbi__get16le(s);
    z += (cast(u32) stbi__get16le(s)) << 16;
    return z;
}

// truncate int to byte without warnings
stbi__bytecast :: inline (x: s32) -> u8 {
    return cast(u8) (x & 255);
}

//////////////////////////////////////////////////////////////////////////////
//
//  generic converter from built-in img_n to req_comp
//    individual types do this automatically as much as possible (e.g. jpeg
//    does all cases internally since it needs to colorspace convert anyway,
//    and it never has alpha, so very few cases ). png can automatically
//    interleave an alpha=255 channel, but falls back to this for other cases
//
//  assume data buffer is malloced, so malloc a new one and free that one
//  only failure mode is malloc failing

stbi__compute_y :: (r: s32, g: s32, b: s32) -> u8 {
    return cast,trunc(u8) (((r*77) + (g*150) + (29*b)) >> 8);
}

stbi__compute_y_16 :: (r: s32, g: s32, b: s32) -> u16 {
    return cast,trunc(u16) (((r*77) + (g*150) + (29*b)) >> 8);
}

// STBI__COMBO(a,b) = a*8+b
stbi__convert_format :: (data: *u8, img_n: s32, req_comp: s32, x: u32, y: u32) -> *u8 {
    if req_comp == img_n || data == null return data;
    assert(req_comp >= 1 && req_comp <= 4);

    good := cast(*u8) stbi__malloc_mad3(req_comp, cast,no_check(s32) x, cast,no_check(s32) y, 0);
    if good == null {
        stbi__free(data);
        return stbi__errpuc("outofmem", "Out of memory");
    }

    xs := cast,no_check(s32) x;
    ys := cast,no_check(s32) y;
    j: s32 = 0;
    while j < ys {
        src  := data + cast(s64) j * cast(s64) xs * cast(s64) img_n;
        dest := good + cast(s64) j * cast(s64) xs * cast(s64) req_comp;
        i: s32 = xs - 1;

        // convert source image with img_n components to one with req_comp components;
        // avoid switch per pixel, so use switch per scanline
        if img_n*8 + req_comp == {
            case 1*8+2;
                while i >= 0 { dest[0] = src[0]; dest[1] = 255; i -= 1; src += 1; dest += 2; }
            case 1*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; i -= 1; src += 1; dest += 3; }
            case 1*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; dest[3] = 255; i -= 1; src += 1; dest += 4; }
            case 2*8+1;
                while i >= 0 { dest[0] = src[0]; i -= 1; src += 2; dest += 1; }
            case 2*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; i -= 1; src += 2; dest += 3; }
            case 2*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; dest[3] = src[1]; i -= 1; src += 2; dest += 4; }
            case 3*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; dest[3] = 255; i -= 1; src += 3; dest += 4; }
            case 3*8+1;
                while i >= 0 { dest[0] = stbi__compute_y(src[0], src[1], src[2]); i -= 1; src += 3; dest += 1; }
            case 3*8+2;
                while i >= 0 { dest[0] = stbi__compute_y(src[0], src[1], src[2]); dest[1] = 255; i -= 1; src += 3; dest += 2; }
            case 4*8+1;
                while i >= 0 { dest[0] = stbi__compute_y(src[0], src[1], src[2]); i -= 1; src += 4; dest += 1; }
            case 4*8+2;
                while i >= 0 { dest[0] = stbi__compute_y(src[0], src[1], src[2]); dest[1] = src[3]; i -= 1; src += 4; dest += 2; }
            case 4*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; i -= 1; src += 4; dest += 3; }
            case;
                assert(false);
                stbi__free(data);
                stbi__free(good);
                return stbi__errpuc("unsupported", "Unsupported format conversion");
        }
        j += 1;
    }

    stbi__free(data);
    return good;
}

stbi__convert_format16 :: (data: *u16, img_n: s32, req_comp: s32, x: u32, y: u32) -> *u16 {
    if req_comp == img_n || data == null return data;
    assert(req_comp >= 1 && req_comp <= 4);

    good := cast(*u16) stbi__malloc_mad4(req_comp, cast,no_check(s32) x, cast,no_check(s32) y, 2, 0);
    if good == null {
        stbi__free(data);
        return cast(*u16) stbi__errpuc("outofmem", "Out of memory");
    }

    xs := cast,no_check(s32) x;
    ys := cast,no_check(s32) y;
    j: s32 = 0;
    while j < ys {
        src  := data + cast(s64) j * cast(s64) xs * cast(s64) img_n;
        dest := good + cast(s64) j * cast(s64) xs * cast(s64) req_comp;
        i: s32 = xs - 1;

        // convert source image with img_n components to one with req_comp components;
        // avoid switch per pixel, so use switch per scanline
        if img_n*8 + req_comp == {
            case 1*8+2;
                while i >= 0 { dest[0] = src[0]; dest[1] = 0xffff; i -= 1; src += 1; dest += 2; }
            case 1*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; i -= 1; src += 1; dest += 3; }
            case 1*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; dest[3] = 0xffff; i -= 1; src += 1; dest += 4; }
            case 2*8+1;
                while i >= 0 { dest[0] = src[0]; i -= 1; src += 2; dest += 1; }
            case 2*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; i -= 1; src += 2; dest += 3; }
            case 2*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[0]; dest[2] = src[0]; dest[3] = src[1]; i -= 1; src += 2; dest += 4; }
            case 3*8+4;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; dest[3] = 0xffff; i -= 1; src += 3; dest += 4; }
            case 3*8+1;
                while i >= 0 { dest[0] = stbi__compute_y_16(src[0], src[1], src[2]); i -= 1; src += 3; dest += 1; }
            case 3*8+2;
                while i >= 0 { dest[0] = stbi__compute_y_16(src[0], src[1], src[2]); dest[1] = 0xffff; i -= 1; src += 3; dest += 2; }
            case 4*8+1;
                while i >= 0 { dest[0] = stbi__compute_y_16(src[0], src[1], src[2]); i -= 1; src += 4; dest += 1; }
            case 4*8+2;
                while i >= 0 { dest[0] = stbi__compute_y_16(src[0], src[1], src[2]); dest[1] = src[3]; i -= 1; src += 4; dest += 2; }
            case 4*8+3;
                while i >= 0 { dest[0] = src[0]; dest[1] = src[1]; dest[2] = src[2]; i -= 1; src += 4; dest += 3; }
            case;
                assert(false);
                stbi__free(data);
                stbi__free(good);
                return cast(*u16) stbi__errpuc("unsupported", "Unsupported format conversion");
        }
        j += 1;
    }

    stbi__free(data);
    return good;
}

stbi__ldr_to_hdr :: (data: *u8, x: s32, y: s32, comp: s32) -> *float {
    gamma_lut: [256] float;
    if data == null return null;
    output := cast(*float) stbi__malloc_mad4(x, y, comp, cast(s32) size_of(float), 0);
    if output == null {
        stbi__free(data);
        return stbi__errpf("outofmem", "Out of memory");
    }
    // use a LUT for gamma since there's only 256 possible inputs
    for i: 0..255 {
        v: float = cast(float) i / 255.0;
        gamma_lut[i] = cast(float) (stbi__pow(v, stbi__l2h_gamma) * cast(float64) stbi__l2h_scale);
    }
    // compute number of non-alpha components
    n: s32 = comp;
    if (comp & 1) == 0 { n = comp - 1; }
    total: s32 = x * y;
    i: s32 = 0;
    while i < total {
        k: s32 = 0;
        while k < n {
            output[i*comp + k] = gamma_lut[data[i*comp + k]];
            k += 1;
        }
        i += 1;
    }
    if n < comp {
        i = 0;
        while i < total {
            output[i*comp + n] = cast(float) data[i*comp + n] / 255.0;
            i += 1;
        }
    }
    stbi__free(data);
    return output;
}

stbi__hdr_to_ldr :: (data: *float, x: s32, y: s32, comp: s32) -> *u8 {
    if data == null return null;
    output := cast(*u8) stbi__malloc_mad3(x, y, comp, 0);
    if output == null {
        stbi__free(data);
        return stbi__errpuc("outofmem", "Out of memory");
    }
    // compute number of non-alpha components
    n: s32 = comp;
    if (comp & 1) == 0 { n = comp - 1; }
    total: s32 = x * y;
    i: s32 = 0;
    while i < total {
        k: s32 = 0;
        while k < n {
            z: float = cast(float) stbi__pow(data[i*comp + k] * stbi__h2l_scale_i, stbi__h2l_gamma_i) * 255 + 0.5;
            if z < 0   { z = 0; }
            if z > 255 { z = 255; }
            output[i*comp + k] = cast(u8) (cast(s32) z); // stbi__float2int
            k += 1;
        }
        if k < comp {
            z: float = data[i*comp + k] * 255 + 0.5;
            if z < 0   { z = 0; }
            if z > 255 { z = 255; }
            output[i*comp + k] = cast(u8) (cast(s32) z); // stbi__float2int
        }
        i += 1;
    }
    stbi__free(data);
    return output;
}

//////////////////////////////////////////////////////////////////////////////
//
// info functions
//

stbi__info2_main :: (s: *stbi__context) -> stbi_info_res {
    res: stbi_info_res;

    if stbi__jpeg_info(s, *res) != 0 return res;
    if stbi__png_info(s, *res)  != 0 return res;
    if stbi__gif_info(s, *res)  != 0 return res;
    if stbi__bmp_info(s, *res)  != 0 return res;
    if stbi__psd_info(s, *res)  != 0 return res;
    if stbi__pnm_info(s, *res)  != 0 return res;
    if stbi__hdr_info(s, *res)  != 0 return res;

    // test tga last because it's a crappy test!
    if stbi__tga_info(s, *res)  != 0 return res;

    res.type = STBI_type_unsupported;
    stbi__err("unknown image type", "Image not of any known type, or corrupt");
    return res;
}

stbi__info_main :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32) -> s32 {
    res := stbi__info2_main(s);
    if res.type == STBI_type_unsupported return 0;
    if x    != null { x.*    = res.x; }
    if y    != null { y.*    = res.y; }
    if comp != null { comp.* = res.comp; }
    return 1;
}

#scope_export

// get image dimensions & components without fully decoding (old api)
stbi_info_from_memory :: (buffer: *u8, len: s32, x: *s32, y: *s32, comp: *s32) -> s32 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__info_main(*s, x, y, comp);
}

stbi_info_from_callbacks :: (c: *stbi_io_callbacks, user: *void, x: *s32, y: *s32, comp: *s32) -> s32 {
    s: stbi__context;
    stbi__start_callbacks(*s, c, user);
    result := stbi__info_main(*s, x, y, comp);
    stbi__stop(*s);
    return result;
}

stbi_info :: (filename: string, x: *s32, y: *s32, comp: *s32) -> s32 {
    data, ok := stbi__read_file(filename);
    if !ok return stbi__err("can't fopen", "Unable to open file");
    result := stbi_info_from_memory(data.data, cast(s32) data.count, x, y, comp);
    if data.data != null { free(data.data); }
    return result;
}

// get image dimensions, components, etc without fully decoding (new api)
stbi_info2_from_memory :: (buffer: *u8, len: s32) -> stbi_info_res {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    return stbi__info2_main(*s);
}

stbi_info2_from_callbacks :: (c: *stbi_io_callbacks, user: *void) -> stbi_info_res {
    s: stbi__context;
    stbi__start_callbacks(*s, c, user);
    return stbi__info2_main(*s);
}

stbi_info2 :: (filename: string) -> stbi_info_res {
    res: stbi_info_res;
    data, ok := stbi__read_file(filename);
    if !ok {
        stbi__err("can't fopen", "Unable to open file");
        return res;
    }
    res = stbi_info2_from_memory(data.data, cast(s32) data.count);
    if data.data != null { free(data.data); }
    return res;
}

stbi_is_16_bit_from_memory :: (buffer: *u8, len: s32) -> s32 {
    s: stbi__context;
    stbi__start_mem(*s, buffer, len);
    r := stbi__info2_main(*s);
    return stbi__b2i(r.type != STBI_type_unsupported && r.is_16_bit != 0);
}

stbi_is_16_bit_from_callbacks :: (c: *stbi_io_callbacks, user: *void) -> s32 {
    s: stbi__context;
    stbi__start_callbacks(*s, c, user);
    r := stbi__info2_main(*s);
    stbi__stop(*s);
    return stbi__b2i(r.type != STBI_type_unsupported && r.is_16_bit != 0);
}

stbi_is_16_bit :: (filename: string) -> s32 {
    data, ok := stbi__read_file(filename);
    if !ok return stbi__err("can't fopen", "Unable to open file");
    result := stbi_is_16_bit_from_memory(data.data, cast(s32) data.count);
    if data.data != null { free(data.data); }
    return result;
}

//////////////////////////////////////////////////////////////////////////////
//
//  stb_image.h v2.34 -> Jai port
//  PART: JPEG decoder (C source lines 1981-4166)
//
//  Only the scalar (non-SIMD) paths are ported (as if STBI_NO_SIMD):
//  stbi__idct_block, stbi__YCbCr_to_RGB_row and stbi__resample_row_hv_2 are
//  the only kernels. Everything inside STBI__SSE2 / STBI_NEON is skipped.
//
//////////////////////////////////////////////////////////////////////////////

#scope_module

//////////////////////////////////////////////////////////////////////////////
//
//  "baseline" JPEG/JFIF decoder
//
//    simple implementation
//      - doesn't support delayed output of y-dimension
//      - simple interface (only one output format: 8-bit interleaved RGB)
//      - doesn't try to recover corrupt jpegs
//      - doesn't allow partial loading, loading multiple at once
//      - still fast on x86 (copying globals into locals doesn't help x86)
//      - allocates lots of intermediate memory (full size of all components)
//        - non-interleaved case requires this anyway
//        - allows good upsampling (see next)
//    high-quality
//      - upsampled channels are bilinearly interpolated, even across blocks
//      - quality integer IDCT derived from IJG's 'slow'
//    performance
//      - fast huffman; reasonable integer IDCT
//      - some SIMD kernels for common paths on targets with SSE2/NEON
//      - uses a lot of intermediate memory, could cache poorly

// huffman decoding acceleration
FAST_BITS :: 9;  // larger handles more cases; smaller stomps less cache

stbi__huffman :: struct {
    fast:    [1 << FAST_BITS] u8;
    // weirdly, repacking this into AoS is a 10% speed loss, instead of a win
    code:    [256] u16;
    values:  [256] u8;
    size:    [257] u8;
    maxcode: [18] u32;
    delta:   [17] s32;   // old 'firstsymbol' - old 'firstcode'
}

// definition of jpeg image component (an anonymous struct inside stbi__jpeg in C)
stbi__jpeg_component :: struct {
    id: s32;
    h, v: s32;
    tq: s32;
    hd, ha: s32;
    dc_pred: s32;

    x, y, w2, h2: s32;
    data: *u8;
    raw_data, raw_coeff: *void;
    linebuf: *u8;
    coeff: *s16;              // progressive only
    coeff_w, coeff_h: s32;    // number of 8x8 coefficient blocks
}

stbi__jpeg :: struct {
    s: *stbi__context;
    huff_dc: [4] stbi__huffman;
    huff_ac: [4] stbi__huffman;
    dequant: [4][64] u16;
    fast_ac: [4][1 << FAST_BITS] s16;

// sizes for components, interleaved MCUs
    img_h_max, img_v_max: s32;
    img_mcu_x, img_mcu_y: s32;
    img_mcu_w, img_mcu_h: s32;

// definition of jpeg image component
    img_comp: [4] stbi__jpeg_component;

    code_buffer: u32;    // jpeg entropy-coded buffer
    code_bits: s32;      // number of valid bits
    marker: u8;          // marker seen while filling entropy buffer
    nomore: s32;         // flag if we saw a marker so must stop

    progressive: s32;
    spec_start: s32;
    spec_end: s32;
    succ_high: s32;
    succ_low: s32;
    eob_run: s32;
    jfif: s32;
    app14_color_transform: s32; // Adobe APP14 tag
    rgb: s32;

    scan_n: s32;
    order: [4] s32;
    restart_interval, todo: s32;

// kernels
    idct_block_kernel: (out: *u8, out_stride: s32, data: *s16);
    YCbCr_to_RGB_kernel: (out: *u8, y: *u8, pcb: *u8, pcr: *u8, count: s32, step: s32);
    resample_row_hv_2_kernel: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8;
}

stbi__build_huffman :: (h: *stbi__huffman, count: *s32) -> s32 {
    k: s32 = 0;
    code: u32;
    // build size list for each symbol (from JPEG spec)
    for i: 0..15 {
        for 0..count[i]-1 {
            h.size[k] = cast,trunc(u8) (i+1);
            k += 1;
            if k >= 257 return stbi__err("bad size list","Corrupt JPEG");
        }
    }
    h.size[k] = 0;

    // compute actual symbols (from jpeg spec)
    code = 0;
    k = 0;
    j: s32 = 1;
    while j <= 16 {
        // compute delta to add to code to compute symbol id
        h.delta[j] = k - cast,no_check(s32) code;
        if (cast(s32) h.size[k]) == j {
            while (cast(s32) h.size[k]) == j {
                h.code[k] = cast,trunc(u16) code;
                k += 1;
                code += 1;
            }
            if code-1 >= ((cast(u32) 1) << j) return stbi__err("bad code lengths","Corrupt JPEG");
        }
        // compute largest code + 1 for this size, preshifted as needed later
        h.maxcode[j] = code << (16-j);
        code <<= 1;
        j += 1;
    }
    h.maxcode[j] = 0xffffffff;

    // build non-spec acceleration table; 255 is flag for not-accelerated
    memset(h.fast.data, 255, 1 << FAST_BITS);
    for i: 0..k-1 {
        s: s32 = h.size[i];
        if s <= FAST_BITS {
            c: s32 = (cast(s32) h.code[i]) << (FAST_BITS-s);
            m: s32 = (cast(s32) 1) << (FAST_BITS-s);
            for jj: 0..m-1 {
                h.fast[c + cast(s32) jj] = cast,trunc(u8) i;
            }
        }
    }
    return 1;
}

// build a table that decodes both magnitude and value of small ACs in
// one go.
stbi__build_fast_ac :: (fast_ac: *s16, h: *stbi__huffman) {
    for i: 0..(1 << FAST_BITS)-1 {
        fast: u8 = h.fast[i];
        fast_ac[i] = 0;
        if fast < 255 {
            rs: s32 = h.values[fast];
            run: s32 = (rs >> 4) & 15;
            magbits: s32 = rs & 15;
            len: s32 = h.size[fast];

            if magbits != 0 && len + magbits <= FAST_BITS {
                // magnitude code followed by receive_extend code
                k: s32 = (((cast(s32) i) << len) & ((1 << FAST_BITS) - 1)) >> (FAST_BITS - magbits);
                m: s32 = (cast(s32) 1) << (magbits - 1);
                if k < m {
                    // C: k += (~0U << magbits) + 1;   (unsigned arithmetic, wraps back into int)
                    k += cast,no_check(s32) (((~(cast(u32) 0)) << magbits) + 1);
                }
                // if the result is small enough, we can fit it in fast_ac table
                if k >= -128 && k <= 127 {
                    fast_ac[i] = cast,trunc(s16) ((k * 256) + (run * 16) + (len + magbits));
                }
            }
        }
    }
}

stbi__grow_buffer_unsafe :: (j: *stbi__jpeg) {
    while true {
        b: u32 = 0;
        if j.nomore == 0 { b = stbi__get8(j.s); }
        if b == 0xff {
            c: s32 = stbi__get8(j.s);
            while c == 0xff { c = stbi__get8(j.s); } // consume fill bytes
            if c != 0 {
                j.marker = cast(u8) c;
                j.nomore = 1;
                return;
            }
        }
        j.code_buffer |= b << (24 - j.code_bits);
        j.code_bits += 8;
        if !(j.code_bits <= 24) break;
    }
}

// (1 << n) - 1
stbi__bmask := u32.[0,1,3,7,15,31,63,127,255,511,1023,2047,4095,8191,16383,32767,65535];

// C macro stbi_lrot (non-MSVC form): rotate left
stbi_lrot :: inline (x: u32, y: s32) -> u32 {
    return (x << y) | (x >> ((-y) & 31));
}

// decode a jpeg huffman value from the bitstream
stbi__jpeg_huff_decode :: inline (j: *stbi__jpeg, h: *stbi__huffman) -> s32 {
    temp: u32;
    c, k: s32;

    if j.code_bits < 16 { stbi__grow_buffer_unsafe(j); }

    // look at the top FAST_BITS and determine what symbol ID it is,
    // if the code is <= FAST_BITS
    c = cast(s32) ((j.code_buffer >> (32 - FAST_BITS)) & ((1 << FAST_BITS)-1));
    k = h.fast[c];
    if k < 255 {
        s: s32 = h.size[k];
        if s > j.code_bits return -1;
        j.code_buffer <<= s;
        j.code_bits -= s;
        return cast(s32) h.values[k];
    }

    // naive test is to shift the code_buffer down so k bits are
    // valid, then test against maxcode. To speed this up, we've
    // preshifted maxcode left so that it has (16-k) 0s at the
    // end; in other words, regardless of the number of bits, it
    // wants to be compared against something shifted to have 16;
    // that way we don't need to shift inside the loop.
    temp = j.code_buffer >> 16;
    k = FAST_BITS+1;
    while true {
        if temp < h.maxcode[k] break;
        k += 1;
    }
    if k == 17 {
        // error! code not found
        j.code_bits -= 16;
        return -1;
    }

    if k > j.code_bits return -1;

    // convert the huffman code to the symbol id
    c = cast,no_check(s32) ((j.code_buffer >> (32 - k)) & stbi__bmask[k]) + h.delta[k];
    if c < 0 || c >= 256 return -1; // symbol id out of bounds!
    assert((((j.code_buffer) >> (32 - cast(s32) h.size[c])) & stbi__bmask[h.size[c]]) == cast(u32) h.code[c]);

    // convert the id to a symbol
    j.code_bits -= k;
    j.code_buffer <<= k;
    return cast(s32) h.values[c];
}

// bias[n] = (-1<<n) + 1
stbi__jbias := s32.[0,-1,-3,-7,-15,-31,-63,-127,-255,-511,-1023,-2047,-4095,-8191,-16383,-32767];

// combined JPEG 'receive' and JPEG 'extend', since baseline
// always extends everything it receives.
stbi__extend_receive :: inline (j: *stbi__jpeg, n: s32) -> s32 {
    k: u32;
    sgn: s32;
    if j.code_bits < n { stbi__grow_buffer_unsafe(j); }
    if j.code_bits < n return 0; // ran out of bits from stream, return 0s intead of continuing

    sgn = cast(s32) (j.code_buffer >> 31); // sign bit always in MSB; 0 if MSB clear (positive), 1 if MSB set (negative)
    k = stbi_lrot(j.code_buffer, n);
    j.code_buffer = k & (~stbi__bmask[n]);
    k &= stbi__bmask[n];
    j.code_bits -= n;
    return (cast(s32) k) + (stbi__jbias[n] & (sgn - 1));
}

// get some unsigned bits
stbi__jpeg_get_bits :: inline (j: *stbi__jpeg, n: s32) -> s32 {
    k: u32;
    if j.code_bits < n { stbi__grow_buffer_unsafe(j); }
    if j.code_bits < n return 0; // ran out of bits from stream, return 0s intead of continuing
    k = stbi_lrot(j.code_buffer, n);
    j.code_buffer = k & (~stbi__bmask[n]);
    k &= stbi__bmask[n];
    j.code_bits -= n;
    return cast(s32) k;
}

stbi__jpeg_get_bit :: inline (j: *stbi__jpeg) -> s32 {
    k: u32;
    if j.code_bits < 1 { stbi__grow_buffer_unsafe(j); }
    if j.code_bits < 1 return 0; // ran out of bits from stream, return 0s intead of continuing
    k = j.code_buffer;
    j.code_buffer <<= 1;
    j.code_bits -= 1;
    return cast,no_check(s32) (k & 0x80000000);
}

// given a value that's at position X in the zigzag stream,
// where does it appear in the 8x8 matrix coded as row-major?
stbi__jpeg_dezigzag := u8.[
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
    // let corrupt input sample past end
    63, 63, 63, 63, 63, 63, 63, 63,
    63, 63, 63, 63, 63, 63, 63
];

// decode one 64-entry block--
stbi__jpeg_decode_block :: (j: *stbi__jpeg, data: *s16, hdc: *stbi__huffman, hac: *stbi__huffman, fac: *s16, b: s32, dequant: *u16) -> s32 {
    diff, dc, k: s32;
    t: s32;

    if j.code_bits < 16 { stbi__grow_buffer_unsafe(j); }
    t = stbi__jpeg_huff_decode(j, hdc);
    if t < 0 || t > 15 return stbi__err("bad huffman code","Corrupt JPEG");

    // 0 all the ac values now so we can do it 32-bits at a time
    memset(data, 0, 64*size_of(s16));

    diff = 0;
    if t != 0 { diff = stbi__extend_receive(j, t); }
    if !stbi__addints_valid(j.img_comp[b].dc_pred, diff) return stbi__err("bad delta","Corrupt JPEG");
    dc = j.img_comp[b].dc_pred + diff;
    j.img_comp[b].dc_pred = dc;
    if !stbi__mul2shorts_valid(dc, cast(s32) dequant[0]) return stbi__err("can't merge dc and ac", "Corrupt JPEG");
    data[0] = cast,trunc(s16) (dc * (cast(s32) dequant[0]));

    // decode AC components, see JPEG spec
    k = 1;
    while true {
        zig: u32;
        c, r, s: s32;
        if j.code_bits < 16 { stbi__grow_buffer_unsafe(j); }
        c = cast(s32) ((j.code_buffer >> (32 - FAST_BITS)) & ((1 << FAST_BITS)-1));
        r = fac[c];
        if r != 0 { // fast-AC path
            k += (r >> 4) & 15; // run
            s = r & 15; // combined length
            if s > j.code_bits return stbi__err("bad huffman code", "Combined length longer than code bits available");
            j.code_buffer <<= s;
            j.code_bits -= s;
            // decode into unzigzag'd location
            zig = stbi__jpeg_dezigzag[k];
            k += 1;
            data[zig] = cast,trunc(s16) ((r >> 8) * (cast(s32) dequant[zig]));
        } else {
            rs: s32 = stbi__jpeg_huff_decode(j, hac);
            if rs < 0 return stbi__err("bad huffman code","Corrupt JPEG");
            s = rs & 15;
            r = rs >> 4;
            if s == 0 {
                if rs != 0xf0 break; // end block
                k += 16;
            } else {
                k += r;
                // decode into unzigzag'd location
                zig = stbi__jpeg_dezigzag[k];
                k += 1;
                data[zig] = cast,trunc(s16) (stbi__extend_receive(j,s) * (cast(s32) dequant[zig]));
            }
        }
        if !(k < 64) break;
    }
    return 1;
}

stbi__jpeg_decode_block_prog_dc :: (j: *stbi__jpeg, data: *s16, hdc: *stbi__huffman, b: s32) -> s32 {
    diff, dc: s32;
    t: s32;
    if j.spec_end != 0 return stbi__err("can't merge dc and ac", "Corrupt JPEG");

    if j.code_bits < 16 { stbi__grow_buffer_unsafe(j); }

    if j.succ_high == 0 {
        // first scan for DC coefficient, must be first
        t = stbi__jpeg_huff_decode(j, hdc);
        if t < 0 || t > 15 return stbi__err("can't merge dc and ac", "Corrupt JPEG");
        diff = 0;
        if t != 0 { diff = stbi__extend_receive(j, t); }

        if !stbi__addints_valid(j.img_comp[b].dc_pred, diff) return stbi__err("bad delta", "Corrupt JPEG");
        dc = j.img_comp[b].dc_pred + diff;
        j.img_comp[b].dc_pred = dc;
        if !stbi__mul2shorts_valid(dc, (cast(s32) 1) << j.succ_low) return stbi__err("can't merge dc and ac", "Corrupt JPEG");
        data[0] = cast,trunc(s16) (dc * ((cast(s32) 1) << j.succ_low));
    } else {
        // refinement scan for DC coefficient
        if stbi__jpeg_get_bit(j) != 0 {
            // C: data[0] += (short) (1 << j->succ_low);   (int arithmetic, truncated back to short;
            //    succ_low <= 13 so the inner (short) cast never changes the value)
            data[0] = cast,trunc(s16) ((cast(s32) data[0]) + ((cast(s32) 1) << j.succ_low));
        }
    }
    return 1;
}

// @OPTIMIZE: store non-zigzagged during the decode passes,
// and only de-zigzag when dequantizing
stbi__jpeg_decode_block_prog_ac :: (j: *stbi__jpeg, data: *s16, hac: *stbi__huffman, fac: *s16) -> s32 {
    k: s32;
    if j.spec_start == 0 return stbi__err("can't merge dc and ac", "Corrupt JPEG");

    if j.succ_high == 0 {
        shift: s32 = j.succ_low;

        if j.eob_run != 0 {
            j.eob_run -= 1;
            return 1;
        }

        k = j.spec_start;
        while true {
            zig: u32;
            c, r, s: s32;
            if j.code_bits < 16 { stbi__grow_buffer_unsafe(j); }
            c = cast(s32) ((j.code_buffer >> (32 - FAST_BITS)) & ((1 << FAST_BITS)-1));
            r = fac[c];
            if r != 0 { // fast-AC path
                k += (r >> 4) & 15; // run
                s = r & 15; // combined length
                if s > j.code_bits return stbi__err("bad huffman code", "Combined length longer than code bits available");
                j.code_buffer <<= s;
                j.code_bits -= s;
                zig = stbi__jpeg_dezigzag[k];
                k += 1;
                data[zig] = cast,trunc(s16) ((r >> 8) * ((cast(s32) 1) << shift));
            } else {
                rs: s32 = stbi__jpeg_huff_decode(j, hac);
                if rs < 0 return stbi__err("bad huffman code","Corrupt JPEG");
                s = rs & 15;
                r = rs >> 4;
                if s == 0 {
                    if r < 15 {
                        j.eob_run = (cast(s32) 1) << r;
                        if r != 0 {
                            j.eob_run += stbi__jpeg_get_bits(j, r);
                        }
                        j.eob_run -= 1;
                        break;
                    }
                    k += 16;
                } else {
                    k += r;
                    zig = stbi__jpeg_dezigzag[k];
                    k += 1;
                    data[zig] = cast,trunc(s16) (stbi__extend_receive(j,s) * ((cast(s32) 1) << shift));
                }
            }
            if !(k <= j.spec_end) break;
        }
    } else {
        // refinement scan for these AC coefficients

        bit: s16 = cast,trunc(s16) ((cast(s32) 1) << j.succ_low);

        if j.eob_run != 0 {
            j.eob_run -= 1;
            k = j.spec_start;
            while k <= j.spec_end {
                p: *s16 = *data[stbi__jpeg_dezigzag[k]];
                if p.* != 0 {
                    if stbi__jpeg_get_bit(j) != 0 {
                        if (p.* & bit) == 0 {
                            if p.* > 0 {
                                p.* = cast,trunc(s16) ((cast(s32) p.*) + (cast(s32) bit));
                            } else {
                                p.* = cast,trunc(s16) ((cast(s32) p.*) - (cast(s32) bit));
                            }
                        }
                    }
                }
                k += 1;
            }
        } else {
            k = j.spec_start;
            while true {
                r, s: s32;
                rs: s32 = stbi__jpeg_huff_decode(j, hac); // @OPTIMIZE see if we can use the fast path here, advance-by-r is so slow, eh
                if rs < 0 return stbi__err("bad huffman code","Corrupt JPEG");
                s = rs & 15;
                r = rs >> 4;
                if s == 0 {
                    if r < 15 {
                        j.eob_run = ((cast(s32) 1) << r) - 1;
                        if r != 0 {
                            j.eob_run += stbi__jpeg_get_bits(j, r);
                        }
                        r = 64; // force end of block
                    } else {
                        // r=15 s=0 should write 16 0s, so we just do
                        // a run of 15 0s and then write s (which is 0),
                        // so we don't have to do anything special here
                    }
                } else {
                    if s != 1 return stbi__err("bad huffman code", "Corrupt JPEG");
                    // sign bit
                    if stbi__jpeg_get_bit(j) != 0 {
                        s = cast(s32) bit;
                    } else {
                        s = -(cast(s32) bit);
                    }
                }

                // advance by r
                while k <= j.spec_end {
                    p: *s16 = *data[stbi__jpeg_dezigzag[k]];
                    k += 1;
                    if p.* != 0 {
                        if stbi__jpeg_get_bit(j) != 0 {
                            if (p.* & bit) == 0 {
                                if p.* > 0 {
                                    p.* = cast,trunc(s16) ((cast(s32) p.*) + (cast(s32) bit));
                                } else {
                                    p.* = cast,trunc(s16) ((cast(s32) p.*) - (cast(s32) bit));
                                }
                            }
                        }
                    } else {
                        if r == 0 {
                            p.* = cast,trunc(s16) s;
                            break;
                        }
                        r -= 1;
                    }
                }
                if !(k <= j.spec_end) break;
            }
        }
    }
    return 1;
}

// take a -128..127 value and stbi__clamp it and convert to 0..255
stbi__clamp :: inline (x: s32) -> u8 {
    // trick to use a single test to catch both cases
    if (cast,no_check(u32) x) > 255 {
        if x < 0 return 0;
        if x > 255 return 255;
    }
    return cast,trunc(u8) x;
}

// C macro: #define stbi__f2f(x)  ((int) (((x) * 4096 + 0.5f)))
// The macro argument is always a double literal, so C does this in double: take float64.
stbi__f2f :: inline (x: float64) -> s32 {
    return cast(s32) (x * 4096.0 + 0.5);
}

// C macro: #define stbi__fsh(x)  ((x) * 4096)
stbi__fsh :: inline (x: s32) -> s32 {
    return x * 4096;
}

// derived from jidctint -- DCT_ISLOW
// (C macro STBI__IDCT_1D, which declared t0..t3, p1..p5, x0..x3 in the caller;
//  here it returns t0, t1, t2, t3, x0, x1, x2, x3 -- the only ones the callers use.)
STBI__IDCT_1D :: inline (s0: s32, s1: s32, s2: s32, s3: s32, s4: s32, s5: s32, s6: s32, s7: s32) -> s32, s32, s32, s32, s32, s32, s32, s32 {
    t0, t1, t2, t3, p1, p2, p3, p4, p5, x0, x1, x2, x3: s32;
    p2 = s2;
    p3 = s6;
    p1 = (p2+p3) * stbi__f2f(0.5411961);
    t2 = p1 + p3*stbi__f2f(-1.847759065);
    t3 = p1 + p2*stbi__f2f( 0.765366865);
    p2 = s0;
    p3 = s4;
    t0 = stbi__fsh(p2+p3);
    t1 = stbi__fsh(p2-p3);
    x0 = t0+t3;
    x3 = t0-t3;
    x1 = t1+t2;
    x2 = t1-t2;
    t0 = s7;
    t1 = s5;
    t2 = s3;
    t3 = s1;
    p3 = t0+t2;
    p4 = t1+t3;
    p1 = t0+t3;
    p2 = t1+t2;
    p5 = (p3+p4)*stbi__f2f( 1.175875602);
    t0 = t0*stbi__f2f( 0.298631336);
    t1 = t1*stbi__f2f( 2.053119869);
    t2 = t2*stbi__f2f( 3.072711026);
    t3 = t3*stbi__f2f( 1.501321110);
    p1 = p5 + p1*stbi__f2f(-0.899976223);
    p2 = p5 + p2*stbi__f2f(-2.562915447);
    p3 = p3*stbi__f2f(-1.961570560);
    p4 = p4*stbi__f2f(-0.390180644);
    t3 += p1+p4;
    t2 += p2+p3;
    t1 += p2+p4;
    t0 += p1+p3;
    return t0, t1, t2, t3, x0, x1, x2, x3;
}

stbi__idct_block :: (out: *u8, out_stride: s32, data: *s16) {
    val: [64] s32 = ---;
    v: *s32 = val.data;
    o: *u8;
    d: *s16 = data;

    // columns
    for 0..7 {
        // if all zeroes, shortcut -- this avoids dequantizing 0s and IDCTing
        if d[ 8]==0 && d[16]==0 && d[24]==0 && d[32]==0
             && d[40]==0 && d[48]==0 && d[56]==0 {
            //    no shortcut                 0     seconds
            //    (1|2|3|4|5|6|7)==0          0     seconds
            //    all separate               -0.047 seconds
            //    1 && 2|3 && 4|5 && 6|7:    -0.047 seconds
            dcterm: s32 = (cast(s32) d[0])*4;
            v[0]  = dcterm;
            v[8]  = dcterm;
            v[16] = dcterm;
            v[24] = dcterm;
            v[32] = dcterm;
            v[40] = dcterm;
            v[48] = dcterm;
            v[56] = dcterm;
        } else {
            t0, t1, t2, t3, x0, x1, x2, x3 := STBI__IDCT_1D(d[ 0],d[ 8],d[16],d[24],d[32],d[40],d[48],d[56]);
            // constants scaled things up by 1<<12; let's bring them back
            // down, but keep 2 extra bits of precision
            x0 += 512; x1 += 512; x2 += 512; x3 += 512;
            v[ 0] = (x0+t3) >> 10;
            v[56] = (x0-t3) >> 10;
            v[ 8] = (x1+t2) >> 10;
            v[48] = (x1-t2) >> 10;
            v[16] = (x2+t1) >> 10;
            v[40] = (x2-t1) >> 10;
            v[24] = (x3+t0) >> 10;
            v[32] = (x3-t0) >> 10;
        }
        d += 1;
        v += 1;
    }

    v = val.data;
    o = out;
    for 0..7 {
        // no fast case since the first 1D IDCT spread components out
        t0, t1, t2, t3, x0, x1, x2, x3 := STBI__IDCT_1D(v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]);
        // constants scaled things up by 1<<12, plus we had 1<<2 from first
        // loop, plus horizontal and vertical each scale by sqrt(8) so together
        // we've got an extra 1<<3, so 1<<17 total we need to remove.
        // so we want to round that, which means adding 0.5 * 1<<17,
        // aka 65536. Also, we'll end up with -128 to 127 that we want
        // to encode as 0..255 by adding 128, so we'll add that before the shift
        x0 += 65536 + (128<<17);
        x1 += 65536 + (128<<17);
        x2 += 65536 + (128<<17);
        x3 += 65536 + (128<<17);
        // tried computing the shifts into temps, or'ing the temps to see
        // if any were out of range, but that was slower
        o[0] = stbi__clamp((x0+t3) >> 17);
        o[7] = stbi__clamp((x0-t3) >> 17);
        o[1] = stbi__clamp((x1+t2) >> 17);
        o[6] = stbi__clamp((x1-t2) >> 17);
        o[2] = stbi__clamp((x2+t1) >> 17);
        o[5] = stbi__clamp((x2-t1) >> 17);
        o[3] = stbi__clamp((x3+t0) >> 17);
        o[4] = stbi__clamp((x3-t0) >> 17);
        v += 8;
        o += out_stride;
    }
}

// (stbi__idct_simd for SSE2 / NEON is not ported)

STBI__MARKER_none :: 0xff;
// if there's a pending marker from the entropy stream, return that
// otherwise, fetch from the stream and get a marker. if there's no
// marker, return 0xff, which is never a valid marker value
stbi__get_marker :: (j: *stbi__jpeg) -> u8 {
    x: u8;
    if j.marker != STBI__MARKER_none { x = j.marker; j.marker = STBI__MARKER_none; return x; }
    x = stbi__get8(j.s);
    if x != 0xff return STBI__MARKER_none;
    while x == 0xff {
        x = stbi__get8(j.s); // consume repeated 0xff fill bytes
    }
    return x;
}

// in each scan, we'll have scan_n components, and the order
// of the components is specified by order[]
STBI__RESTART :: inline (x: s32) -> bool { return x >= 0xd0 && x <= 0xd7; }

// after a restart interval, stbi__jpeg_reset the entropy decoder and
// the dc prediction
stbi__jpeg_reset :: (j: *stbi__jpeg) {
    j.code_bits = 0;
    j.code_buffer = 0;
    j.nomore = 0;
    j.img_comp[0].dc_pred = 0;
    j.img_comp[1].dc_pred = 0;
    j.img_comp[2].dc_pred = 0;
    j.img_comp[3].dc_pred = 0;
    j.marker = STBI__MARKER_none;
    if j.restart_interval != 0 {
        j.todo = j.restart_interval;
    } else {
        j.todo = 0x7fffffff;
    }
    j.eob_run = 0;
    // no more than 1<<31 MCUs if no restart_interal? that's plenty safe,
    // since we don't even allow 1<<30 pixels
}

stbi__parse_entropy_coded_data :: (z: *stbi__jpeg) -> s32 {
    stbi__jpeg_reset(z);
    if z.progressive == 0 {
        if z.scan_n == 1 {
            data: [64] s16 = ---;   // STBI__SIMD_ALIGN(short, data[64])
            n: s32 = z.order[0];
            // non-interleaved data, we just need to process one block at a time,
            // in trivial scanline order
            // number of blocks to do just depends on how many actual "pixels" this
            // component has, independent of interleaved MCU blocking and such
            w: s32 = (z.img_comp[n].x+7) >> 3;
            h: s32 = (z.img_comp[n].y+7) >> 3;
            for j: 0..h-1 {
                for i: 0..w-1 {
                    ha: s32 = z.img_comp[n].ha;
                    if stbi__jpeg_decode_block(z, data.data, *z.huff_dc[z.img_comp[n].hd], *z.huff_ac[ha], z.fast_ac[ha].data, n, z.dequant[z.img_comp[n].tq].data) == 0 return 0;
                    z.idct_block_kernel(z.img_comp[n].data + z.img_comp[n].w2 * (cast(s32) j) * 8 + (cast(s32) i) * 8, z.img_comp[n].w2, data.data);
                    // every data block is an MCU, so countdown the restart interval
                    z.todo -= 1;
                    if z.todo <= 0 {
                        if z.code_bits < 24 { stbi__grow_buffer_unsafe(z); }
                        // if it's NOT a restart, then just bail, so we get corrupt data
                        // rather than no data
                        if !STBI__RESTART(z.marker) return 1;
                        stbi__jpeg_reset(z);
                    }
                }
            }
            // (C: return 1; -- falls through to the single return at the end)
        } else { // interleaved
            data: [64] s16 = ---;   // STBI__SIMD_ALIGN(short, data[64])
            for j: 0..z.img_mcu_y-1 {
                for i: 0..z.img_mcu_x-1 {
                    // scan an interleaved mcu... process scan_n components in order
                    for k: 0..z.scan_n-1 {
                        n: s32 = z.order[k];
                        // scan out an mcu's worth of this component; that's just determined
                        // by the basic H and V specified for the component
                        for y: 0..z.img_comp[n].v-1 {
                            for x: 0..z.img_comp[n].h-1 {
                                x2: s32 = ((cast(s32) i) * z.img_comp[n].h + (cast(s32) x)) * 8;
                                y2: s32 = ((cast(s32) j) * z.img_comp[n].v + (cast(s32) y)) * 8;
                                ha: s32 = z.img_comp[n].ha;
                                if stbi__jpeg_decode_block(z, data.data, *z.huff_dc[z.img_comp[n].hd], *z.huff_ac[ha], z.fast_ac[ha].data, n, z.dequant[z.img_comp[n].tq].data) == 0 return 0;
                                z.idct_block_kernel(z.img_comp[n].data + z.img_comp[n].w2 * y2 + x2, z.img_comp[n].w2, data.data);
                            }
                        }
                    }
                    // after all interleaved components, that's an interleaved MCU,
                    // so now count down the restart interval
                    z.todo -= 1;
                    if z.todo <= 0 {
                        if z.code_bits < 24 { stbi__grow_buffer_unsafe(z); }
                        if !STBI__RESTART(z.marker) return 1;
                        stbi__jpeg_reset(z);
                    }
                }
            }
            // (C: return 1;)
        }
    } else {
        if z.scan_n == 1 {
            n: s32 = z.order[0];
            // non-interleaved data, we just need to process one block at a time,
            // in trivial scanline order
            // number of blocks to do just depends on how many actual "pixels" this
            // component has, independent of interleaved MCU blocking and such
            w: s32 = (z.img_comp[n].x+7) >> 3;
            h: s32 = (z.img_comp[n].y+7) >> 3;
            for j: 0..h-1 {
                for i: 0..w-1 {
                    data: *s16 = z.img_comp[n].coeff + 64 * ((cast(s32) i) + (cast(s32) j) * z.img_comp[n].coeff_w);
                    // if we're out of data, just skip decoding this MCU
                    // progressive coeffs got initialized at setup so this is fine
                    if z.nomore == 0 {
                        if z.spec_start == 0 {
                            if stbi__jpeg_decode_block_prog_dc(z, data, *z.huff_dc[z.img_comp[n].hd], n) == 0 return 0;
                        } else {
                            ha: s32 = z.img_comp[n].ha;
                            if stbi__jpeg_decode_block_prog_ac(z, data, *z.huff_ac[ha], z.fast_ac[ha].data) == 0 return 0;
                        }
                    }
                    // every data block is an MCU, so countdown the restart interval
                    z.todo -= 1;
                    if z.todo <= 0 {
                        if z.code_bits < 24 { stbi__grow_buffer_unsafe(z); }
                        if !STBI__RESTART(z.marker) return 1;
                        stbi__jpeg_reset(z);
                    }
                }
            }
            // (C: return 1;)
        } else { // interleaved
            for j: 0..z.img_mcu_y-1 {
                for i: 0..z.img_mcu_x-1 {
                    // scan an interleaved mcu... process scan_n components in order
                    for k: 0..z.scan_n-1 {
                        n: s32 = z.order[k];
                        // scan out an mcu's worth of this component; that's just determined
                        // by the basic H and V specified for the component
                        for y: 0..z.img_comp[n].v-1 {
                            for x: 0..z.img_comp[n].h-1 {
                                x2: s32 = ((cast(s32) i) * z.img_comp[n].h + (cast(s32) x));
                                y2: s32 = ((cast(s32) j) * z.img_comp[n].v + (cast(s32) y));
                                data: *s16 = z.img_comp[n].coeff + 64 * (x2 + y2 * z.img_comp[n].coeff_w);
                                if stbi__jpeg_decode_block_prog_dc(z, data, *z.huff_dc[z.img_comp[n].hd], n) == 0 return 0;
                            }
                        }
                    }
                    // after all interleaved components, that's an interleaved MCU,
                    // so now count down the restart interval
                    z.todo -= 1;
                    if z.todo <= 0 {
                        if z.code_bits < 24 { stbi__grow_buffer_unsafe(z); }
                        if !STBI__RESTART(z.marker) return 1;
                        stbi__jpeg_reset(z);
                    }
                }
            }
            // (C: return 1;)
        }
    }
    return 1;
}

stbi__jpeg_dequantize :: (data: *s16, dequant: *u16) {
    for i: 0..63 {
        // C: data[i] *= dequant[i];   (int arithmetic, truncated back to short)
        data[i] = cast,trunc(s16) ((cast(s32) data[i]) * (cast(s32) dequant[i]));
    }
}

stbi__jpeg_finish :: (z: *stbi__jpeg) {
    if z.progressive != 0 {
        // dequantize and idct the data
        for n: 0..z.s.img_n-1 {
            w: s32 = (z.img_comp[n].x+7) >> 3;
            h: s32 = (z.img_comp[n].y+7) >> 3;
            for j: 0..h-1 {
                for i: 0..w-1 {
                    data: *s16 = z.img_comp[n].coeff + 64 * ((cast(s32) i) + (cast(s32) j) * z.img_comp[n].coeff_w);
                    stbi__jpeg_dequantize(data, z.dequant[z.img_comp[n].tq].data);
                    z.idct_block_kernel(z.img_comp[n].data + z.img_comp[n].w2 * (cast(s32) j) * 8 + (cast(s32) i) * 8, z.img_comp[n].w2, data);
                }
            }
        }
    }
}

// static const tags used by stbi__process_marker / stbi__process_frame_header
stbi__jpeg_jfif_tag  := u8.[#char "J", #char "F", #char "I", #char "F", 0];
stbi__jpeg_adobe_tag := u8.[#char "A", #char "d", #char "o", #char "b", #char "e", 0];
stbi__jpeg_rgb_tag   := u8.[#char "R", #char "G", #char "B"];

stbi__process_marker :: (z: *stbi__jpeg, m: s32) -> s32 {
    L: s32;
    if m == STBI__MARKER_none { // no marker found
        return stbi__err("expected marker","Corrupt JPEG");

    } else if m == 0xDD { // DRI - specify restart interval
        if stbi__get16be(z.s) != 4 return stbi__err("bad DRI len","Corrupt JPEG");
        z.restart_interval = stbi__get16be(z.s);
        return 1;

    } else if m == 0xDB { // DQT - define quantization table
        L = stbi__get16be(z.s)-2;
        while L > 0 {
            q: s32 = stbi__get8(z.s);
            p: s32 = q >> 4;
            sixteen: bool = (p != 0);
            t: s32 = q & 15;
            if p != 0 && p != 1 return stbi__err("bad DQT type","Corrupt JPEG");
            if t > 3 return stbi__err("bad DQT table","Corrupt JPEG");

            for i: 0..63 {
                if sixteen {
                    z.dequant[t][stbi__jpeg_dezigzag[i]] = cast,trunc(u16) stbi__get16be(z.s);
                } else {
                    z.dequant[t][stbi__jpeg_dezigzag[i]] = stbi__get8(z.s);
                }
            }
            if sixteen { L -= 129; } else { L -= 65; }
        }
        if L == 0 return 1;
        return 0;

    } else if m == 0xC4 { // DHT - define huffman table
        L = stbi__get16be(z.s)-2;
        while L > 0 {
            v: *u8;
            sizes: [16] s32;
            n: s32 = 0;
            q: s32 = stbi__get8(z.s);
            tc: s32 = q >> 4;
            th: s32 = q & 15;
            if tc > 1 || th > 3 return stbi__err("bad DHT header","Corrupt JPEG");
            for i: 0..15 {
                sizes[i] = stbi__get8(z.s);
                n += sizes[i];
            }
            if n > 256 return stbi__err("bad DHT header","Corrupt JPEG"); // Loop over i < n would write past end of values!
            L -= 17;
            if tc == 0 {
                if stbi__build_huffman(*z.huff_dc[th], sizes.data) == 0 return 0;
                v = z.huff_dc[th].values.data;
            } else {
                if stbi__build_huffman(*z.huff_ac[th], sizes.data) == 0 return 0;
                v = z.huff_ac[th].values.data;
            }
            for i: 0..n-1 {
                v[i] = stbi__get8(z.s);
            }
            if tc != 0 {
                stbi__build_fast_ac(z.fast_ac[th].data, *z.huff_ac[th]);
            }
            L -= n;
        }
        if L == 0 return 1;
        return 0;
    }

    // check for comment block or APP blocks
    if (m >= 0xE0 && m <= 0xEF) || m == 0xFE {
        L = stbi__get16be(z.s);
        if L < 2 {
            if m == 0xFE {
                return stbi__err("bad COM len","Corrupt JPEG");
            } else {
                return stbi__err("bad APP len","Corrupt JPEG");
            }
        }
        L -= 2;

        if m == 0xE0 && L >= 5 { // JFIF APP0 segment
            ok: s32 = 1;
            for i: 0..4 {
                if stbi__get8(z.s) != stbi__jpeg_jfif_tag[i] {
                    ok = 0;
                }
            }
            L -= 5;
            if ok != 0 {
                z.jfif = 1;
            }
        } else if m == 0xEE && L >= 12 { // Adobe APP14 segment
            ok: s32 = 1;
            for i: 0..5 {
                if stbi__get8(z.s) != stbi__jpeg_adobe_tag[i] {
                    ok = 0;
                }
            }
            L -= 6;
            if ok != 0 {
                stbi__get8(z.s); // version
                stbi__get16be(z.s); // flags0
                stbi__get16be(z.s); // flags1
                z.app14_color_transform = stbi__get8(z.s); // color transform
                L -= 6;
            }
        }

        stbi__skip(z.s, L);
        return 1;
    }

    return stbi__err("unknown marker","Corrupt JPEG");
}

// after we see SOS
stbi__process_scan_header :: (z: *stbi__jpeg) -> s32 {
    Ls: s32 = stbi__get16be(z.s);
    z.scan_n = stbi__get8(z.s);
    if z.scan_n < 1 || z.scan_n > 4 || z.scan_n > z.s.img_n return stbi__err("bad SOS component count","Corrupt JPEG");
    if Ls != 6+2*z.scan_n return stbi__err("bad SOS len","Corrupt JPEG");
    for i: 0..z.scan_n-1 {
        id: s32 = stbi__get8(z.s);
        which: s32 = 0;
        q: s32 = stbi__get8(z.s);
        while which < z.s.img_n {
            if z.img_comp[which].id == id break;
            which += 1;
        }
        if which == z.s.img_n return 0; // no match
        z.img_comp[which].hd = q >> 4;   if z.img_comp[which].hd > 3 return stbi__err("bad DC huff","Corrupt JPEG");
        z.img_comp[which].ha = q & 15;   if z.img_comp[which].ha > 3 return stbi__err("bad AC huff","Corrupt JPEG");
        z.order[i] = which;
    }

    {
        aa: s32;
        z.spec_start = stbi__get8(z.s);
        z.spec_end   = stbi__get8(z.s); // should be 63, but might be 0
        aa = stbi__get8(z.s);
        z.succ_high = (aa >> 4);
        z.succ_low  = (aa & 15);
        if z.progressive != 0 {
            if z.spec_start > 63 || z.spec_end > 63  || z.spec_start > z.spec_end || z.succ_high > 13 || z.succ_low > 13 {
                return stbi__err("bad SOS", "Corrupt JPEG");
            }
        } else {
            if z.spec_start != 0 return stbi__err("bad SOS","Corrupt JPEG");
            if z.succ_high != 0 || z.succ_low != 0 return stbi__err("bad SOS","Corrupt JPEG");
            z.spec_end = 63;
        }
    }

    return 1;
}

stbi__free_jpeg_components :: (z: *stbi__jpeg, ncomp: s32, why: s32) -> s32 {
    for i: 0..ncomp-1 {
        if z.img_comp[i].raw_data != null {
            stbi__free(z.img_comp[i].raw_data);
            z.img_comp[i].raw_data = null;
            z.img_comp[i].data = null;
        }
        if z.img_comp[i].raw_coeff != null {
            stbi__free(z.img_comp[i].raw_coeff);
            z.img_comp[i].raw_coeff = null;
            z.img_comp[i].coeff = null;
        }
        if z.img_comp[i].linebuf != null {
            stbi__free(z.img_comp[i].linebuf);
            z.img_comp[i].linebuf = null;
        }
    }
    return why;
}

stbi__process_frame_header :: (z: *stbi__jpeg, scan: s32) -> s32 {
    s: *stbi__context = z.s;
    Lf, p, q, c: s32;
    h_max: s32 = 1;
    v_max: s32 = 1;
    Lf = stbi__get16be(s);                    if Lf < 11 return stbi__err("bad SOF len","Corrupt JPEG"); // JPEG
    p  = stbi__get8(s);                       if p != 8 return stbi__err("only 8-bit","JPEG format not supported: 8-bit only"); // JPEG baseline
    s.img_y = cast(u32) stbi__get16be(s);     if s.img_y == 0 return stbi__err("no header height", "JPEG format not supported: delayed height"); // Legal, but we don't handle it--but neither does IJG
    s.img_x = cast(u32) stbi__get16be(s);     if s.img_x == 0 return stbi__err("0 width","Corrupt JPEG"); // JPEG requires
    if s.img_y > cast(u32) STBI_MAX_DIMENSIONS return stbi__err("too large","Very large image (corrupt?)");
    if s.img_x > cast(u32) STBI_MAX_DIMENSIONS return stbi__err("too large","Very large image (corrupt?)");
    c = stbi__get8(s);
    if c != 3 && c != 1 && c != 4 return stbi__err("bad component count","Corrupt JPEG");
    s.img_n = c;
    for i: 0..c-1 {
        z.img_comp[i].data = null;
        z.img_comp[i].linebuf = null;
    }

    if Lf != 8+3*s.img_n return stbi__err("bad SOF len","Corrupt JPEG");

    z.rgb = 0;
    for i: 0..s.img_n-1 {
        z.img_comp[i].id = stbi__get8(s);
        if s.img_n == 3 && z.img_comp[i].id == cast(s32) stbi__jpeg_rgb_tag[i] {
            z.rgb += 1;
        }
        q = stbi__get8(s);
        z.img_comp[i].h = (q >> 4);  if z.img_comp[i].h == 0 || z.img_comp[i].h > 4 return stbi__err("bad H","Corrupt JPEG");
        z.img_comp[i].v = q & 15;    if z.img_comp[i].v == 0 || z.img_comp[i].v > 4 return stbi__err("bad V","Corrupt JPEG");
        z.img_comp[i].tq = stbi__get8(s);  if z.img_comp[i].tq > 3 return stbi__err("bad TQ","Corrupt JPEG");
    }

    if scan != STBI__SCAN_load return 1;

    if !stbi__mad3sizes_valid(cast(s32) s.img_x, cast(s32) s.img_y, s.img_n, 0) return stbi__err("too large", "Image too large to decode");

    for i: 0..s.img_n-1 {
        if z.img_comp[i].h > h_max { h_max = z.img_comp[i].h; }
        if z.img_comp[i].v > v_max { v_max = z.img_comp[i].v; }
    }

    // check that plane subsampling factors are integer ratios; our resamplers can't deal with fractional ratios
    // and I've never seen a non-corrupted JPEG file actually use them
    for i: 0..s.img_n-1 {
        if h_max % z.img_comp[i].h != 0 return stbi__err("bad H","Corrupt JPEG");
        if v_max % z.img_comp[i].v != 0 return stbi__err("bad V","Corrupt JPEG");
    }

    // compute interleaved mcu info
    z.img_h_max = h_max;
    z.img_v_max = v_max;
    z.img_mcu_w = h_max * 8;
    z.img_mcu_h = v_max * 8;
    // these sizes can't be more than 17 bits
    // (C: unsigned arithmetic since img_x/img_y are unsigned)
    z.img_mcu_x = cast(s32) ((s.img_x + cast(u32) z.img_mcu_w - 1) / cast(u32) z.img_mcu_w);
    z.img_mcu_y = cast(s32) ((s.img_y + cast(u32) z.img_mcu_h - 1) / cast(u32) z.img_mcu_h);

    for i: 0..s.img_n-1 {
        // number of effective pixels (e.g. for non-interleaved MCU)
        z.img_comp[i].x = cast(s32) ((s.img_x * cast(u32) z.img_comp[i].h + cast(u32) h_max - 1) / cast(u32) h_max);
        z.img_comp[i].y = cast(s32) ((s.img_y * cast(u32) z.img_comp[i].v + cast(u32) v_max - 1) / cast(u32) v_max);
        // to simplify generation, we'll allocate enough memory to decode
        // the bogus oversized data from using interleaved MCUs and their
        // big blocks (e.g. a 16x16 iMCU on an image of width 33); we won't
        // discard the extra data until colorspace conversion
        //
        // img_mcu_x, img_mcu_y: <=17 bits; comp[i].h and .v are <=4 (checked earlier)
        // so these muls can't overflow with 32-bit ints (which we require)
        z.img_comp[i].w2 = z.img_mcu_x * z.img_comp[i].h * 8;
        z.img_comp[i].h2 = z.img_mcu_y * z.img_comp[i].v * 8;
        z.img_comp[i].coeff = null;
        z.img_comp[i].raw_coeff = null;
        z.img_comp[i].linebuf = null;
        z.img_comp[i].raw_data = stbi__malloc_mad2(z.img_comp[i].w2, z.img_comp[i].h2, 15);
        if z.img_comp[i].raw_data == null {
            return stbi__free_jpeg_components(z, (cast(s32) i) + 1, stbi__err("outofmem", "Out of memory"));
        }
        // align blocks for idct using mmx/sse
        z.img_comp[i].data = cast(*u8) ((cast(s64) z.img_comp[i].raw_data + 15) & (~(cast(s64) 15)));
        if z.progressive != 0 {
            // w2, h2 are multiples of 8 (see above)
            z.img_comp[i].coeff_w = z.img_comp[i].w2 / 8;
            z.img_comp[i].coeff_h = z.img_comp[i].h2 / 8;
            z.img_comp[i].raw_coeff = stbi__malloc_mad3(z.img_comp[i].w2, z.img_comp[i].h2, cast(s32) size_of(s16), 15);
            if z.img_comp[i].raw_coeff == null {
                return stbi__free_jpeg_components(z, (cast(s32) i) + 1, stbi__err("outofmem", "Out of memory"));
            }
            z.img_comp[i].coeff = cast(*s16) ((cast(s64) z.img_comp[i].raw_coeff + 15) & (~(cast(s64) 15)));
            // 0 all the coeffs now so they're guaranteed to be initialized
            memset(z.img_comp[i].coeff, 0, (cast(s64) (z.img_comp[i].w2 * z.img_comp[i].h2)) * size_of(s16));
        }
    }

    return 1;
}

// use comparisons since in some cases we handle more than one case (e.g. SOF)
stbi__DNL :: inline (x: s32) -> bool { return x == 0xdc; }
stbi__SOI :: inline (x: s32) -> bool { return x == 0xd8; }
stbi__EOI :: inline (x: s32) -> bool { return x == 0xd9; }
stbi__SOF :: inline (x: s32) -> bool { return x == 0xc0 || x == 0xc1 || x == 0xc2; }
stbi__SOS :: inline (x: s32) -> bool { return x == 0xda; }

stbi__SOF_progressive :: inline (x: s32) -> bool { return x == 0xc2; }

stbi__decode_jpeg_header :: (z: *stbi__jpeg, scan: s32) -> s32 {
    m: s32;
    z.jfif = 0;
    z.app14_color_transform = -1; // valid values are 0,1,2
    z.marker = STBI__MARKER_none; // initialize cached marker to empty
    m = stbi__get_marker(z);
    if !stbi__SOI(m) return stbi__err("no SOI","Corrupt JPEG");
    if scan == STBI__SCAN_type return 1;
    m = stbi__get_marker(z);
    while !stbi__SOF(m) {
        if stbi__process_marker(z,m) == 0 return 0;
        m = stbi__get_marker(z);
        while m == STBI__MARKER_none {
            // some files have extra padding after their blocks, so ok, we'll scan
            if stbi__at_eof(z.s) != 0 return stbi__err("no SOF", "Corrupt JPEG");
            m = stbi__get_marker(z);
        }
    }
    if stbi__SOF_progressive(m) {
        z.progressive = 1;
    } else {
        z.progressive = 0;
    }
    if stbi__process_frame_header(z, scan) == 0 return 0;
    return 1;
}

stbi__skip_jpeg_junk_at_end :: (j: *stbi__jpeg) -> u8 {
    // some JPEGs have junk at end, skip over it but if we find what looks
    // like a valid marker, resume there
    while stbi__at_eof(j.s) == 0 {
        x: u8 = stbi__get8(j.s);
        while x == 0xff { // might be a marker
            if stbi__at_eof(j.s) != 0 return STBI__MARKER_none;
            x = stbi__get8(j.s);
            if x != 0x00 && x != 0xff {
                // not a stuffed zero or lead-in to another marker, looks
                // like an actual marker, return it
                return x;
            }
            // stuffed zero has x=0 now which ends the loop, meaning we go
            // back to regular scan loop.
            // repeated 0xff keeps trying to read the next byte of the marker.
        }
    }
    return STBI__MARKER_none;
}

// decode image to YCbCr format
stbi__decode_jpeg_image :: (j: *stbi__jpeg) -> s32 {
    m: s32;
    got_data: s32 = 0;
    for mm: 0..3 {
        j.img_comp[mm].raw_data = null;
        j.img_comp[mm].raw_coeff = null;
    }
    j.restart_interval = 0;
    if stbi__decode_jpeg_header(j, STBI__SCAN_load) == 0 return 0;
    m = stbi__get_marker(j);
    while !stbi__EOI(m) {
        if stbi__SOS(m) {
            got_data = 1;
            if stbi__process_scan_header(j) == 0 return 0;
            if stbi__parse_entropy_coded_data(j) == 0 return 0;
            if j.marker == STBI__MARKER_none {
                j.marker = stbi__skip_jpeg_junk_at_end(j);
                // if we reach eof without hitting a marker, stbi__get_marker() below will fail and we'll eventually return 0
            }
            m = stbi__get_marker(j);
            if STBI__RESTART(m) {
                m = stbi__get_marker(j);
            }
        } else if stbi__DNL(m) {
            Ld: s32 = stbi__get16be(j.s);
            NL: u32 = cast(u32) stbi__get16be(j.s);
            if Ld != 4 return stbi__err("bad DNL len", "Corrupt JPEG");
            if NL != j.s.img_y return stbi__err("bad DNL height", "Corrupt JPEG");
            m = stbi__get_marker(j);
        } else {
            if stbi__process_marker(j, m) == 0 return 0;
            m = stbi__get_marker(j);
        }
    }
    if j.progressive != 0 {
        stbi__jpeg_finish(j);
    }
    return got_data;
}

// static jfif-centered resampling (across block boundaries)

// (C parameter names in0/in1 renamed to in_near/in_far so every resampler has the identical signature)
resample_row_func :: #type (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8;

// C macro: #define stbi__div4(x) ((stbi_uc) ((x) >> 2))
stbi__div4 :: inline (x: s32) -> u8 {
    return cast,trunc(u8) (x >> 2);
}

resample_row_1 :: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8 {
    // STBI_NOTUSED(out, in_far, w, hs)
    return in_near;
}

stbi__resample_row_v_2 :: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8 {
    // need to generate two samples vertically for every one in input
    for i: 0..w-1 {
        out[i] = stbi__div4(3*(cast(s32) in_near[i]) + (cast(s32) in_far[i]) + 2);
    }
    return out;
}

stbi__resample_row_h_2 :: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8 {
    // need to generate two samples horizontally for every one in input
    i: s32;
    input: *u8 = in_near;

    if w == 1 {
        // if only one sample, can't do any interpolation
        out[0] = input[0];
        out[1] = input[0];
        return out;
    }

    out[0] = input[0];
    out[1] = stbi__div4((cast(s32) input[0])*3 + (cast(s32) input[1]) + 2);
    i = 1;
    while i < w-1 {
        n: s32 = 3*(cast(s32) input[i]) + 2;
        out[i*2+0] = stbi__div4(n + (cast(s32) input[i-1]));
        out[i*2+1] = stbi__div4(n + (cast(s32) input[i+1]));
        i += 1;
    }
    out[i*2+0] = stbi__div4((cast(s32) input[w-2])*3 + (cast(s32) input[w-1]) + 2);
    out[i*2+1] = input[w-1];

    // STBI_NOTUSED(in_far, hs)

    return out;
}

// C macro: #define stbi__div16(x) ((stbi_uc) ((x) >> 4))
stbi__div16 :: inline (x: s32) -> u8 {
    return cast,trunc(u8) (x >> 4);
}

stbi__resample_row_hv_2 :: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8 {
    // need to generate 2x2 samples for every one in input
    t0, t1: s32;
    if w == 1 {
        out[0] = stbi__div4(3*(cast(s32) in_near[0]) + (cast(s32) in_far[0]) + 2);
        out[1] = out[0];
        return out;
    }

    t1 = 3*(cast(s32) in_near[0]) + (cast(s32) in_far[0]);
    out[0] = stbi__div4(t1+2);
    for i: 1..w-1 {
        t0 = t1;
        t1 = 3*(cast(s32) in_near[i]) + (cast(s32) in_far[i]);
        out[i*2-1] = stbi__div16(3*t0 + t1 + 8);
        out[i*2  ] = stbi__div16(3*t1 + t0 + 8);
    }
    out[w*2-1] = stbi__div4(t1+2);

    // STBI_NOTUSED(hs)

    return out;
}

// (stbi__resample_row_hv_2_simd for SSE2 / NEON is not ported)

stbi__resample_row_generic :: (out: *u8, in_near: *u8, in_far: *u8, w: s32, hs: s32) -> *u8 {
    // resample with nearest-neighbor
    // STBI_NOTUSED(in_far)
    for i: 0..w-1 {
        for jj: 0..hs-1 {
            out[(cast(s32) i)*hs + (cast(s32) jj)] = in_near[i];
        }
    }
    return out;
}

// this is a reduced-precision calculation of YCbCr-to-RGB introduced
// to make sure the code produces the same results in both SIMD and scalar
// C macro: #define stbi__float2fixed(x)  (((int) ((x) * 4096.0f + 0.5f)) << 8)
// The macro argument is always a double literal (double * float = double in C): take float64.
stbi__float2fixed :: inline (x: float64) -> s32 {
    return (cast(s32) (x * 4096.0 + 0.5)) << 8;
}

stbi__YCbCr_to_RGB_row :: (out: *u8, y: *u8, pcb: *u8, pcr: *u8, count: s32, step: s32) {
    o: *u8 = out;   // (C modifies the 'out' parameter)
    for i: 0..count-1 {
        y_fixed: s32 = ((cast(s32) y[i]) << 20) + (1<<19); // rounding
        r, g, b: s32;
        cr: s32 = (cast(s32) pcr[i]) - 128;
        cb: s32 = (cast(s32) pcb[i]) - 128;
        r = y_fixed +  cr * stbi__float2fixed(1.40200);
        // C: ... + ((cb*-stbi__float2fixed(0.34414f)) & 0xffff0000)   (same bit pattern as an s32 mask)
        g = y_fixed + (cr * (-stbi__float2fixed(0.71414))) + ((cb * (-stbi__float2fixed(0.34414))) & (cast,no_check(s32) (cast(u32) 0xffff0000)));
        b = y_fixed                                         +   cb * stbi__float2fixed(1.77200);
        r >>= 20;
        g >>= 20;
        b >>= 20;
        if (cast,no_check(u32) r) > 255 { if r < 0 { r = 0; } else { r = 255; } }
        if (cast,no_check(u32) g) > 255 { if g < 0 { g = 0; } else { g = 255; } }
        if (cast,no_check(u32) b) > 255 { if b < 0 { b = 0; } else { b = 255; } }
        o[0] = cast,trunc(u8) r;
        o[1] = cast,trunc(u8) g;
        o[2] = cast,trunc(u8) b;
        o[3] = 255;
        o += step;
    }
}

// (stbi__YCbCr_to_RGB_simd for SSE2 / NEON is not ported)

// set up the kernels
stbi__setup_jpeg :: (j: *stbi__jpeg) {
    j.idct_block_kernel = stbi__idct_block;
    j.YCbCr_to_RGB_kernel = stbi__YCbCr_to_RGB_row;
    j.resample_row_hv_2_kernel = stbi__resample_row_hv_2;
    // (SSE2 / NEON kernel selection is not ported)
}

// clean up the temporary component buffers
stbi__cleanup_jpeg :: (j: *stbi__jpeg) {
    stbi__free_jpeg_components(j, j.s.img_n, 0);
}

stbi__resample :: struct {
    resample: resample_row_func;
    line0, line1: *u8;
    hs, vs: s32;    // expansion factor in each axis
    w_lores: s32;   // horizontal pixels pre-expansion
    ystep: s32;     // how far through vertical expansion we are
    ypos: s32;      // which pre-expansion row we're on
}

// fast 0..255 * 0..255 => 0..255 rounded multiplication
stbi__blinn_8x8 :: (x: u8, y: u8) -> u8 {
    t: u32 = (cast(u32) x) * (cast(u32) y) + 128;
    return cast,trunc(u8) ((t + (t >> 8)) >> 8);
}

load_jpeg_image :: (z: *stbi__jpeg, out_x: *s32, out_y: *s32, comp: *s32, req_comp: s32) -> *u8 {
    n, decode_n, is_rgb: s32;
    z.s.img_n = 0; // make stbi__cleanup_jpeg safe

    // validate req_comp
    if req_comp < 0 || req_comp > 4 return stbi__errpuc("bad req_comp", "Internal error");

    // load a jpeg image from whichever source, but leave in YCbCr format
    if stbi__decode_jpeg_image(z) == 0 { stbi__cleanup_jpeg(z); return null; }

    // determine actual number of components to generate
    if req_comp != 0 {
        n = req_comp;
    } else if z.s.img_n >= 3 {
        n = 3;
    } else {
        n = 1;
    }

    is_rgb = 0;
    if z.s.img_n == 3 && (z.rgb == 3 || (z.app14_color_transform == 0 && z.jfif == 0)) {
        is_rgb = 1;
    }

    if z.s.img_n == 3 && n < 3 && is_rgb == 0 {
        decode_n = 1;
    } else {
        decode_n = z.s.img_n;
    }

    // nothing to do if no components requested; check this now to avoid
    // accessing uninitialized coutput[0] later
    if decode_n <= 0 { stbi__cleanup_jpeg(z); return null; }

    // resample and color-convert
    i, j: u32;
    output: *u8;
    coutput: [4] *u8;   // { NULL, NULL, NULL, NULL }

    res_comp: [4] stbi__resample;

    for k: 0..decode_n-1 {
        r: *stbi__resample = *res_comp[k];

        // allocate line buffer big enough for upsampling off the edges
        // with upsample factor of 4
        z.img_comp[k].linebuf = cast(*u8) stbi__malloc((cast(s64) z.s.img_x) + 3);
        if z.img_comp[k].linebuf == null { stbi__cleanup_jpeg(z); return stbi__errpuc("outofmem", "Out of memory"); }

        r.hs      = z.img_h_max / z.img_comp[k].h;
        r.vs      = z.img_v_max / z.img_comp[k].v;
        r.ystep   = r.vs >> 1;
        r.w_lores = cast(s32) ((z.s.img_x + cast(u32) r.hs - 1) / cast(u32) r.hs);
        r.ypos    = 0;
        r.line0   = z.img_comp[k].data;
        r.line1   = z.img_comp[k].data;

        if r.hs == 1 && r.vs == 1 {
            r.resample = resample_row_1;
        } else if r.hs == 1 && r.vs == 2 {
            r.resample = stbi__resample_row_v_2;
        } else if r.hs == 2 && r.vs == 1 {
            r.resample = stbi__resample_row_h_2;
        } else if r.hs == 2 && r.vs == 2 {
            r.resample = z.resample_row_hv_2_kernel;
        } else {
            r.resample = stbi__resample_row_generic;
        }
    }

    // can't error after this so, this is safe
    output = cast(*u8) stbi__malloc_mad3(n, cast(s32) z.s.img_x, cast(s32) z.s.img_y, 1);
    if output == null { stbi__cleanup_jpeg(z); return stbi__errpuc("outofmem", "Out of memory"); }

    // now go ahead and resample
    j = 0;
    while j < z.s.img_y {
        out: *u8 = output + cast(s64) ((cast(u32) n) * z.s.img_x * j);
        for k: 0..decode_n-1 {
            r: *stbi__resample = *res_comp[k];
            y_bot: bool = r.ystep >= (r.vs >> 1);
            in_a: *u8 = ifx y_bot then r.line1 else r.line0;
            in_b: *u8 = ifx y_bot then r.line0 else r.line1;
            coutput[k] = r.resample(z.img_comp[k].linebuf, in_a, in_b, r.w_lores, r.hs);
            r.ystep += 1;
            if r.ystep >= r.vs {
                r.ystep = 0;
                r.line0 = r.line1;
                r.ypos += 1;
                if r.ypos < z.img_comp[k].y {
                    r.line1 += z.img_comp[k].w2;
                }
            }
        }
        if n >= 3 {
            y: *u8 = coutput[0];
            if z.s.img_n == 3 {
                if is_rgb != 0 {
                    i = 0;
                    while i < z.s.img_x {
                        out[0] = y[i];
                        out[1] = coutput[1][i];
                        out[2] = coutput[2][i];
                        out[3] = 255;
                        out += n;
                        i += 1;
                    }
                } else {
                    z.YCbCr_to_RGB_kernel(out, y, coutput[1], coutput[2], cast(s32) z.s.img_x, n);
                }
            } else if z.s.img_n == 4 {
                if z.app14_color_transform == 0 { // CMYK
                    i = 0;
                    while i < z.s.img_x {
                        m: u8 = coutput[3][i];
                        out[0] = stbi__blinn_8x8(coutput[0][i], m);
                        out[1] = stbi__blinn_8x8(coutput[1][i], m);
                        out[2] = stbi__blinn_8x8(coutput[2][i], m);
                        out[3] = 255;
                        out += n;
                        i += 1;
                    }
                } else if z.app14_color_transform == 2 { // YCCK
                    z.YCbCr_to_RGB_kernel(out, y, coutput[1], coutput[2], cast(s32) z.s.img_x, n);
                    i = 0;
                    while i < z.s.img_x {
                        m: u8 = coutput[3][i];
                        out[0] = stbi__blinn_8x8(cast,trunc(u8) (255 - (cast(s32) out[0])), m);
                        out[1] = stbi__blinn_8x8(cast,trunc(u8) (255 - (cast(s32) out[1])), m);
                        out[2] = stbi__blinn_8x8(cast,trunc(u8) (255 - (cast(s32) out[2])), m);
                        out += n;
                        i += 1;
                    }
                } else { // YCbCr + alpha?  Ignore the fourth channel for now
                    z.YCbCr_to_RGB_kernel(out, y, coutput[1], coutput[2], cast(s32) z.s.img_x, n);
                }
            } else {
                i = 0;
                while i < z.s.img_x {
                    out[0] = y[i];
                    out[1] = y[i];
                    out[2] = y[i];
                    out[3] = 255; // not used if n==3
                    out += n;
                    i += 1;
                }
            }
        } else {
            if is_rgb != 0 {
                if n == 1 {
                    i = 0;
                    while i < z.s.img_x {
                        out.* = stbi__compute_y(coutput[0][i], coutput[1][i], coutput[2][i]);
                        out += 1;
                        i += 1;
                    }
                } else {
                    i = 0;
                    while i < z.s.img_x {
                        out[0] = stbi__compute_y(coutput[0][i], coutput[1][i], coutput[2][i]);
                        out[1] = 255;
                        i += 1;
                        out += 2;
                    }
                }
            } else if z.s.img_n == 4 && z.app14_color_transform == 0 {
                i = 0;
                while i < z.s.img_x {
                    m: u8 = coutput[3][i];
                    r: u8 = stbi__blinn_8x8(coutput[0][i], m);
                    g: u8 = stbi__blinn_8x8(coutput[1][i], m);
                    b: u8 = stbi__blinn_8x8(coutput[2][i], m);
                    out[0] = stbi__compute_y(r, g, b);
                    out[1] = 255;
                    out += n;
                    i += 1;
                }
            } else if z.s.img_n == 4 && z.app14_color_transform == 2 {
                i = 0;
                while i < z.s.img_x {
                    out[0] = stbi__blinn_8x8(cast,trunc(u8) (255 - (cast(s32) coutput[0][i])), coutput[3][i]);
                    out[1] = 255;
                    out += n;
                    i += 1;
                }
            } else {
                y: *u8 = coutput[0];
                if n == 1 {
                    i = 0;
                    while i < z.s.img_x {
                        out[i] = y[i];
                        i += 1;
                    }
                } else {
                    i = 0;
                    while i < z.s.img_x {
                        out.* = y[i];
                        out += 1;
                        out.* = 255;
                        out += 1;
                        i += 1;
                    }
                }
            }
        }
        j += 1;
    }
    stbi__cleanup_jpeg(z);
    out_x.* = cast(s32) z.s.img_x;
    out_y.* = cast(s32) z.s.img_y;
    if comp != null { // report original components, not output
        if z.s.img_n >= 3 { comp.* = 3; } else { comp.* = 1; }
    }
    return output;
}

stbi__jpeg_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    result: *u8;
    j: *stbi__jpeg = cast(*stbi__jpeg) stbi__malloc(size_of(stbi__jpeg));
    if j == null return stbi__errpuc("outofmem", "Out of memory");
    memset(j, 0, size_of(stbi__jpeg));
    // STBI_NOTUSED(ri)
    j.s = s;
    stbi__setup_jpeg(j);
    result = load_jpeg_image(j, x, y, comp, req_comp);
    stbi__free(j);
    return result;
}

stbi__jpeg_test :: (s: *stbi__context) -> s32 {
    r: s32;
    j: *stbi__jpeg = cast(*stbi__jpeg) stbi__malloc(size_of(stbi__jpeg));
    if j == null return stbi__err("outofmem", "Out of memory");
    memset(j, 0, size_of(stbi__jpeg));
    j.s = s;
    stbi__setup_jpeg(j);
    r = stbi__decode_jpeg_header(j, STBI__SCAN_type);
    stbi__rewind(s);
    stbi__free(j);
    return r;
}

stbi__jpeg_info_raw :: (j: *stbi__jpeg, x: *s32, y: *s32, comp: *s32) -> s32 {
    if stbi__decode_jpeg_header(j, STBI__SCAN_header) == 0 {
        stbi__rewind(j.s);
        return 0;
    }
    if x != null { x.* = cast(s32) j.s.img_x; }
    if y != null { y.* = cast(s32) j.s.img_y; }
    if comp != null {
        if j.s.img_n >= 3 { comp.* = 3; } else { comp.* = 1; }
    }
    return 1;
}

stbi__jpeg_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    result: s32;
    j: *stbi__jpeg = cast(*stbi__jpeg) stbi__malloc(size_of(stbi__jpeg));
    if j == null return stbi__err("outofmem", "Out of memory");
    memset(j, 0, size_of(stbi__jpeg));
    j.s = s;
    result = stbi__jpeg_info_raw(j, *res.x, *res.y, *res.comp);
    if result != 0 {
        res.type = STBI_type_jpeg;
    }
    stbi__free(j);
    return result;
}
// ===========================================================================
//  stb_image.h v2.34 -> Jai port
//  Part: zlib decoder (STBI_NO_ZLIB section) + PNG loader (STBI_NO_PNG section)
//  C source lines 4167 .. 5404
// ===========================================================================

#scope_module

// public domain zlib decode    v0.2  Sean Barrett 2006-11-18
//    simple implementation
//      - all input must be provided in an upfront buffer
//      - all output is written to a single output buffer (can malloc/realloc)
//    performance
//      - fast huffman

// fast-way is faster to check than jpeg huffman, but slow way is slower
STBI__ZFAST_BITS :: 9; // accelerate all cases in default tables
STBI__ZFAST_MASK :: (1 << STBI__ZFAST_BITS) - 1;
STBI__ZNSYMS     :: 288; // number of symbols in literal/length alphabet

// zlib-style huffman encoding
// (jpegs packs from left, zlib from right, so can't share code)
stbi__zhuffman :: struct {
    fast:        [1 << STBI__ZFAST_BITS] u16;
    firstcode:   [16] u16;
    maxcode:     [17] s32;
    firstsymbol: [16] u16;
    size:        [STBI__ZNSYMS] u8;
    value:       [STBI__ZNSYMS] u16;
}

stbi__bitreverse16 :: (n_in: s32) -> s32 {
    n := n_in;
    n = ((n & 0xAAAA) >>  1) | ((n & 0x5555) << 1);
    n = ((n & 0xCCCC) >>  2) | ((n & 0x3333) << 2);
    n = ((n & 0xF0F0) >>  4) | ((n & 0x0F0F) << 4);
    n = ((n & 0xFF00) >>  8) | ((n & 0x00FF) << 8);
    return n;
}

stbi__bit_reverse :: (v: s32, bits: s32) -> s32 {
    assert(bits <= 16);
    // to bit reverse n bits, reverse 16 and shift
    // e.g. 11 bits, bit reverse and shift away 5
    return stbi__bitreverse16(v) >> (16 - bits);
}

stbi__zbuild_huffman :: (z: *stbi__zhuffman, sizelist: *u8, num: s32) -> s32 {
    k: s32 = 0;
    code: s32;
    next_code: [16] s32;
    sizes: [17] s32;    // zero-initialized (C: memset(sizes, 0, sizeof(sizes)))

    // DEFLATE spec for generating codes
    memset(z.fast.data, 0, size_of(type_of(z.fast)));
    for i: 0..num-1 {
        sizes[sizelist[i]] += 1;
    }
    sizes[0] = 0;
    for i: 1..15 {
        if sizes[i] > ((cast(s32) 1) << (cast(s32) i)) return stbi__err("bad sizes", "Corrupt PNG");
    }
    code = 0;
    for i: 1..15 {
        next_code[i] = code;
        z.firstcode[i]   = cast,trunc(u16) code;
        z.firstsymbol[i] = cast,trunc(u16) k;
        code = (code + sizes[i]);
        if sizes[i] != 0 {
            if code - 1 >= ((cast(s32) 1) << (cast(s32) i)) return stbi__err("bad codelengths", "Corrupt PNG");
        }
        z.maxcode[i] = code << (16 - cast(s32) i); // preshift for inner loop
        code <<= 1;
        k += sizes[i];
    }
    z.maxcode[16] = 0x10000; // sentinel
    for i: 0..num-1 {
        s: s32 = cast(s32) sizelist[i];
        if s != 0 {
            c: s32 = next_code[s] - cast(s32) z.firstcode[s] + cast(s32) z.firstsymbol[s];
            fastv: u16 = cast,trunc(u16) ((s << 9) | (cast(s32) i));
            z.size[c]  = cast,trunc(u8) s;
            z.value[c] = cast,trunc(u16) i;
            if s <= STBI__ZFAST_BITS {
                j: s32 = stbi__bit_reverse(next_code[s], s);
                while j < (1 << STBI__ZFAST_BITS) {
                    z.fast[j] = fastv;
                    j += ((cast(s32) 1) << s);
                }
            }
            next_code[s] += 1;
        }
    }
    return 1;
}

// zlib-from-memory implementation for PNG reading
//    because PNG allows splitting the zlib stream arbitrarily,
//    and it's annoying structurally to have PNG call ZLIB call PNG,
//    we require PNG read all the IDATs and combine them into a single
//    memory buffer

stbi__zbuf :: struct {
    zbuffer, zbuffer_end: *u8;
    num_bits: s32;
    hit_zeof_once: s32;
    code_buffer: u32;

    zout: *u8;
    zout_start: *u8;
    zout_end: *u8;
    z_expandable: s32;

    z_length, z_distance: stbi__zhuffman;
}

stbi__zeof :: (z: *stbi__zbuf) -> s32 {
    if z.zbuffer >= z.zbuffer_end return 1;
    return 0;
}

stbi__zget8 :: (z: *stbi__zbuf) -> u8 {
    if stbi__zeof(z) != 0 return 0;
    c := z.zbuffer.*;
    z.zbuffer += 1;
    return c;
}

stbi__fill_bits :: (z: *stbi__zbuf) {
    while true {
        if z.code_buffer >= ((cast(u32) 1) << (cast(u32) z.num_bits)) {
            z.zbuffer = z.zbuffer_end;  /* treat this as EOF so we fail. */
            return;
        }
        z.code_buffer |= (cast(u32) stbi__zget8(z)) << (cast(u32) z.num_bits);
        z.num_bits += 8;
        if z.num_bits > 24 break;
    }
}

stbi__zreceive :: (z: *stbi__zbuf, n: s32) -> u32 {
    k: u32;
    if z.num_bits < n { stbi__fill_bits(z); }
    k = z.code_buffer & (((cast(u32) 1) << (cast(u32) n)) - 1);
    z.code_buffer >>= cast(u32) n;
    z.num_bits -= n;
    return k;
}

stbi__zhuffman_decode_slowpath :: (a: *stbi__zbuf, z: *stbi__zhuffman) -> s32 {
    b, s, k: s32;
    // not resolved by fast table, so compute it the slow way
    // use jpeg approach, which requires MSbits at top
    k = stbi__bit_reverse(cast,no_check(s32) a.code_buffer, 16);
    s = STBI__ZFAST_BITS + 1;
    while true {
        if k < z.maxcode[s] break;
        s += 1;
    }
    if s >= 16 return -1; // invalid code!
    // code size is s, so:
    b = (k >> (16 - s)) - cast(s32) z.firstcode[s] + cast(s32) z.firstsymbol[s];
    if b >= STBI__ZNSYMS return -1; // some data was corrupt somewhere!
    if cast(s32) z.size[b] != s return -1;  // was originally an assert, but report failure instead.
    a.code_buffer >>= cast(u32) s;
    a.num_bits -= s;
    return cast(s32) z.value[b];
}

stbi__zhuffman_decode :: (a: *stbi__zbuf, z: *stbi__zhuffman) -> s32 {
    b, s: s32;
    if a.num_bits < 16 {
        if stbi__zeof(a) != 0 {
            if a.hit_zeof_once == 0 {
                // This is the first time we hit eof, insert 16 extra padding btis
                // to allow us to keep going; if we actually consume any of them
                // though, that is invalid data. This is caught later.
                a.hit_zeof_once = 1;
                a.num_bits += 16; // add 16 implicit zero bits
            } else {
                // We already inserted our extra 16 padding bits and are again
                // out, this stream is actually prematurely terminated.
                return -1;
            }
        } else {
            stbi__fill_bits(a);
        }
    }
    b = cast(s32) z.fast[a.code_buffer & STBI__ZFAST_MASK];
    if b != 0 {
        s = b >> 9;
        a.code_buffer >>= cast(u32) s;
        a.num_bits -= s;
        return b & 511;
    }
    return stbi__zhuffman_decode_slowpath(a, z);
}

stbi__zexpand :: (z: *stbi__zbuf, zout: *u8, n: s32) -> s32 {  // need to make room for n bytes
    q: *u8;
    cur, limit, old_limit: u32;
    z.zout = zout;
    if z.z_expandable == 0 return stbi__err("output buffer limit", "Corrupt PNG");
    cur   = cast(u32) (cast(s64) z.zout     - cast(s64) z.zout_start);
    limit = cast(u32) (cast(s64) z.zout_end - cast(s64) z.zout_start);
    old_limit = limit;
    if limit == 0 { limit = 1; }
    if 0xFFFF_FFFF - cur < cast(u32) n return stbi__err("outofmem", "Out of memory");  // UINT_MAX
    while cur + cast(u32) n > limit {
        if limit > 0xFFFF_FFFF / 2 return stbi__err("outofmem", "Out of memory");
        limit *= 2;
    }
    q = cast(*u8) stbi__realloc_sized(z.zout_start, cast(s64) old_limit, cast(s64) limit);
    // STBI_NOTUSED(old_limit);
    if q == null return stbi__err("outofmem", "Out of memory");
    z.zout_start = q;
    z.zout       = q + cur;
    z.zout_end   = q + limit;
    return 1;
}

stbi__zlength_base := s32.[
   3,4,5,6,7,8,9,10,11,13,
   15,17,19,23,27,31,35,43,51,59,
   67,83,99,115,131,163,195,227,258,0,0 ];

stbi__zlength_extra := s32.[
   0,0,0,0,0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,0,0,0 ];

stbi__zdist_base := s32.[ 1,2,3,4,5,7,9,13,17,25,33,49,65,97,129,193,
   257,385,513,769,1025,1537,2049,3073,4097,6145,8193,12289,16385,24577,0,0 ];

stbi__zdist_extra := s32.[
   0,0,0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,0,0 ];

stbi__parse_huffman_block :: (a: *stbi__zbuf) -> s32 {
    zout := a.zout;
    while true {
        z := stbi__zhuffman_decode(a, *a.z_length);
        if z < 256 {
            if z < 0 return stbi__err("bad huffman code", "Corrupt PNG"); // error in huffman codes
            if zout >= a.zout_end {
                if stbi__zexpand(a, zout, 1) == 0 return 0;
                zout = a.zout;
            }
            zout.* = cast,trunc(u8) z;
            zout += 1;
        } else {
            p: *u8;
            len, dist: s32;
            if z == 256 {
                a.zout = zout;
                if a.hit_zeof_once != 0 && a.num_bits < 16 {
                    // The first time we hit zeof, we inserted 16 extra zero bits into our bit
                    // buffer so the decoder can just do its speculative decoding. But if we
                    // actually consumed any of those bits (which is the case when num_bits < 16),
                    // the stream actually read past the end so it is malformed.
                    return stbi__err("unexpected end", "Corrupt PNG");
                }
                return 1;
            }
            if z >= 286 return stbi__err("bad huffman code", "Corrupt PNG"); // per DEFLATE, length codes 286 and 287 must not appear in compressed data
            z -= 257;
            len = stbi__zlength_base[z];
            if stbi__zlength_extra[z] != 0 { len += cast(s32) stbi__zreceive(a, stbi__zlength_extra[z]); }
            z = stbi__zhuffman_decode(a, *a.z_distance);
            if z < 0 || z >= 30 return stbi__err("bad huffman code", "Corrupt PNG"); // per DEFLATE, distance codes 30 and 31 must not appear in compressed data
            dist = stbi__zdist_base[z];
            if stbi__zdist_extra[z] != 0 { dist += cast(s32) stbi__zreceive(a, stbi__zdist_extra[z]); }
            if cast(s64) zout - cast(s64) a.zout_start < cast(s64) dist return stbi__err("bad dist", "Corrupt PNG");
            if cast(s64) len > cast(s64) a.zout_end - cast(s64) zout {
                if stbi__zexpand(a, zout, len) == 0 return 0;
                zout = a.zout;
            }
            p = zout - dist;
            if dist == 1 { // run of one byte; common in images.
                v := p.*;
                while len > 0 {
                    zout.* = v;
                    zout += 1;
                    len -= 1;
                }
            } else {
                while len > 0 {
                    zout.* = p.*;
                    zout += 1;
                    p += 1;
                    len -= 1;
                }
            }
        }
    }
    return 0; // unreachable
}

// (static const local "length_dezigzag" of stbi__compute_huffman_codes)
stbi__length_dezigzag := u8.[ 16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1,15 ];

stbi__compute_huffman_codes :: (a: *stbi__zbuf) -> s32 {
    z_codelength: stbi__zhuffman;
    lencodes: [286+32+137] u8 = ---; //padding for maximum single op
    codelength_sizes: [19] u8;   // zero-initialized (C: memset(codelength_sizes, 0, ...))
    n: s32;

    hlit  := cast(s32) stbi__zreceive(a, 5) + 257;
    hdist := cast(s32) stbi__zreceive(a, 5) + 1;
    hclen := cast(s32) stbi__zreceive(a, 4) + 4;
    ntot  := hlit + hdist;

    for i: 0..hclen-1 {
        s := cast(s32) stbi__zreceive(a, 3);
        codelength_sizes[stbi__length_dezigzag[i]] = cast,trunc(u8) s;
    }
    if stbi__zbuild_huffman(*z_codelength, codelength_sizes.data, 19) == 0 return 0;

    n = 0;
    while n < ntot {
        c := stbi__zhuffman_decode(a, *z_codelength);
        if c < 0 || c >= 19 return stbi__err("bad codelengths", "Corrupt PNG");
        if c < 16 {
            lencodes[n] = cast,trunc(u8) c;
            n += 1;
        } else {
            fill: u8 = 0;
            if c == 16 {
                c = cast(s32) stbi__zreceive(a, 2) + 3;
                if n == 0 return stbi__err("bad codelengths", "Corrupt PNG");
                fill = lencodes[n-1];
            } else if c == 17 {
                c = cast(s32) stbi__zreceive(a, 3) + 3;
            } else if c == 18 {
                c = cast(s32) stbi__zreceive(a, 7) + 11;
            } else {
                return stbi__err("bad codelengths", "Corrupt PNG");
            }
            if ntot - n < c return stbi__err("bad codelengths", "Corrupt PNG");
            memset(lencodes.data + n, fill, c);
            n += c;
        }
    }
    if n != ntot return stbi__err("bad codelengths", "Corrupt PNG");
    if stbi__zbuild_huffman(*a.z_length, lencodes.data, hlit) == 0 return 0;
    if stbi__zbuild_huffman(*a.z_distance, lencodes.data + hlit, hdist) == 0 return 0;
    return 1;
}

stbi__parse_uncompressed_block :: (a: *stbi__zbuf) -> s32 {
    header: [4] u8;
    len, nlen, k: s32;
    if (a.num_bits & 7) != 0 {
        stbi__zreceive(a, a.num_bits & 7); // discard
    }
    // drain the bit-packed data into header
    k = 0;
    while a.num_bits > 0 {
        header[k] = cast,trunc(u8) (a.code_buffer & 255); // suppress MSVC run-time check
        k += 1;
        a.code_buffer >>= 8;
        a.num_bits -= 8;
    }
    if a.num_bits < 0 return stbi__err("zlib corrupt", "Corrupt PNG");
    // now fill header the normal way
    while k < 4 {
        header[k] = stbi__zget8(a);
        k += 1;
    }
    len  = (cast(s32) header[1]) * 256 + (cast(s32) header[0]);
    nlen = (cast(s32) header[3]) * 256 + (cast(s32) header[2]);
    if nlen != (len ^ 0xffff) return stbi__err("zlib corrupt", "Corrupt PNG");
    if a.zbuffer + len > a.zbuffer_end return stbi__err("read past buffer", "Corrupt PNG");
    if a.zout + len > a.zout_end {
        if stbi__zexpand(a, a.zout, len) == 0 return 0;
    }
    memcpy(a.zout, a.zbuffer, len);
    a.zbuffer += len;
    a.zout += len;
    return 1;
}

stbi__parse_zlib_header :: (a: *stbi__zbuf) -> s32 {
    cmf: s32 = cast(s32) stbi__zget8(a);
    cm:  s32 = cmf & 15;
    /* int cinfo = cmf >> 4; */
    flg: s32 = cast(s32) stbi__zget8(a);
    if stbi__zeof(a) != 0 return stbi__err("bad zlib header", "Corrupt PNG"); // zlib spec
    if (cmf*256 + flg) % 31 != 0 return stbi__err("bad zlib header", "Corrupt PNG"); // zlib spec
    if (flg & 32) != 0 return stbi__err("no preset dict", "Corrupt PNG"); // preset dictionary not allowed in png
    if cm != 8 return stbi__err("bad compression", "Corrupt PNG"); // DEFLATE required for png
    // window = 1 << (8 + cinfo)... but who cares, we fully buffer output
    return 1;
}

stbi__zdefault_length := u8.[
   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,
   8,8,8,8,8,8,8,8,8,8,8,8,8,8,8,8, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
   9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9, 9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,9,
   7,7,7,7,7,7,7,7,7,7,7,7,7,7,7,7, 7,7,7,7,7,7,7,7,8,8,8,8,8,8,8,8
];
stbi__zdefault_distance := u8.[
   5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5,5
];
/*
Init algorithm:
{
   int i;   // use <= to match clearly with spec
   for (i=0; i <= 143; ++i)     stbi__zdefault_length[i]   = 8;
   for (   ; i <= 255; ++i)     stbi__zdefault_length[i]   = 9;
   for (   ; i <= 279; ++i)     stbi__zdefault_length[i]   = 7;
   for (   ; i <= 287; ++i)     stbi__zdefault_length[i]   = 8;

   for (i=0; i <=  31; ++i)     stbi__zdefault_distance[i] = 5;
}
*/

stbi__parse_zlib :: (a: *stbi__zbuf, parse_header: s32) -> s32 {
    final, type: s32;
    if parse_header != 0 {
        if stbi__parse_zlib_header(a) == 0 return 0;
    }
    a.num_bits = 0;
    a.code_buffer = 0;
    a.hit_zeof_once = 0;
    while true {
        final = cast(s32) stbi__zreceive(a, 1);
        type  = cast(s32) stbi__zreceive(a, 2);
        if type == 0 {
            if stbi__parse_uncompressed_block(a) == 0 return 0;
        } else if type == 3 {
            return 0;
        } else {
            if type == 1 {
                // use fixed code lengths
                if stbi__zbuild_huffman(*a.z_length  , stbi__zdefault_length.data  , STBI__ZNSYMS) == 0 return 0;
                if stbi__zbuild_huffman(*a.z_distance, stbi__zdefault_distance.data,  32) == 0 return 0;
            } else {
                if stbi__compute_huffman_codes(a) == 0 return 0;
            }
            if stbi__parse_huffman_block(a) == 0 return 0;
        }
        if final != 0 break;
    }
    return 1;
}

stbi__do_zlib :: (a: *stbi__zbuf, obuf: *u8, olen: s32, expandable: s32, parse_header: s32) -> s32 {
    a.zout_start = obuf;
    a.zout       = obuf;
    a.zout_end   = obuf + olen;
    a.z_expandable = expandable;

    return stbi__parse_zlib(a, parse_header);
}

#scope_export

stbi_zlib_decode_malloc_guesssize :: (buffer: *u8, len: s32, initial_size: s32, outlen: *s32) -> *u8 {
    a: stbi__zbuf;
    p := cast(*u8) stbi__malloc(initial_size);
    if p == null return null;
    a.zbuffer = buffer;
    a.zbuffer_end = buffer + len;
    if stbi__do_zlib(*a, p, initial_size, 1, 1) != 0 {
        if outlen != null { outlen.* = cast,trunc(s32) (cast(s64) a.zout - cast(s64) a.zout_start); }
        return a.zout_start;
    } else {
        stbi__free(a.zout_start);
        return null;
    }
}

stbi_zlib_decode_malloc :: (buffer: *u8, len: s32, outlen: *s32) -> *u8 {
    return stbi_zlib_decode_malloc_guesssize(buffer, len, 16384, outlen);
}

stbi_zlib_decode_malloc_guesssize_headerflag :: (buffer: *u8, len: s32, initial_size: s32, outlen: *s32, parse_header: s32) -> *u8 {
    a: stbi__zbuf;
    p := cast(*u8) stbi__malloc(initial_size);
    if p == null return null;
    a.zbuffer = buffer;
    a.zbuffer_end = buffer + len;
    if stbi__do_zlib(*a, p, initial_size, 1, parse_header) != 0 {
        if outlen != null { outlen.* = cast,trunc(s32) (cast(s64) a.zout - cast(s64) a.zout_start); }
        return a.zout_start;
    } else {
        stbi__free(a.zout_start);
        return null;
    }
}

stbi_zlib_decode_buffer :: (obuffer: *u8, olen: s32, ibuffer: *u8, ilen: s32) -> s32 {
    a: stbi__zbuf;
    a.zbuffer = ibuffer;
    a.zbuffer_end = ibuffer + ilen;
    if stbi__do_zlib(*a, obuffer, olen, 0, 1) != 0 {
        return cast,trunc(s32) (cast(s64) a.zout - cast(s64) a.zout_start);
    } else {
        return -1;
    }
}

stbi_zlib_decode_noheader_malloc :: (buffer: *u8, len: s32, outlen: *s32) -> *u8 {
    a: stbi__zbuf;
    p := cast(*u8) stbi__malloc(16384);
    if p == null return null;
    a.zbuffer = buffer;
    a.zbuffer_end = buffer + len;
    if stbi__do_zlib(*a, p, 16384, 1, 0) != 0 {
        if outlen != null { outlen.* = cast,trunc(s32) (cast(s64) a.zout - cast(s64) a.zout_start); }
        return a.zout_start;
    } else {
        stbi__free(a.zout_start);
        return null;
    }
}

stbi_zlib_decode_noheader_buffer :: (obuffer: *u8, olen: s32, ibuffer: *u8, ilen: s32) -> s32 {
    a: stbi__zbuf;
    a.zbuffer = ibuffer;
    a.zbuffer_end = ibuffer + ilen;
    if stbi__do_zlib(*a, obuffer, olen, 0, 0) != 0 {
        return cast,trunc(s32) (cast(s64) a.zout - cast(s64) a.zout_start);
    } else {
        return -1;
    }
}

#scope_module

// public domain "baseline" PNG decoder   v0.10  Sean Barrett 2006-11-18
//    simple implementation
//      - only 8-bit samples
//      - no CRC checking
//      - allocates lots of intermediate memory
//        - avoids problem of streaming data between subsystems
//        - avoids explicit window management
//    performance
//      - uses stb_zlib, a PD zlib implementation with fast huffman decoding

stbi__pngchunk :: struct {
    length: u32;
    type: u32;
}

stbi__get_chunk_header :: (s: *stbi__context) -> stbi__pngchunk {
    c: stbi__pngchunk;
    c.length = stbi__get32be(s);
    c.type   = stbi__get32be(s);
    return c;
}

// (static const local "png_sig" of stbi__check_png_header)
stbi__png_sig := u8.[ 137,80,78,71,13,10,26,10 ];

stbi__check_png_header :: (s: *stbi__context) -> s32 {
    for i: 0..7 {
        if stbi__get8(s) != stbi__png_sig[i] return stbi__err("bad png sig", "Not a PNG");
    }
    return 1;
}

stbi__png :: struct {
    s: *stbi__context;
    idata, expanded, out: *u8;
    depth: s32;
    is_iphone: s32;
}


STBI__F_none  :: 0;
STBI__F_sub   :: 1;
STBI__F_up    :: 2;
STBI__F_avg   :: 3;
STBI__F_paeth :: 4;
// synthetic filter used for first scanline to avoid needing a dummy row of 0s
STBI__F_avg_first :: 5;

first_row_filter := u8.[
    STBI__F_none,
    STBI__F_sub,
    STBI__F_none,
    STBI__F_avg_first,
    STBI__F_sub // Paeth with b=c=0 turns out to be equivalent to sub
];

stbi__paeth :: (a: s32, b: s32, c: s32) -> s32 {
    // This formulation looks very different from the reference in the PNG spec, but is
    // actually equivalent and has favorable data dependencies and admits straightforward
    // generation of branch-free code, which helps performance significantly.
    thresh: s32 = c*3 - (a + b);
    lo: s32 = ifx a < b then a else b;
    hi: s32 = ifx a < b then b else a;
    t0: s32 = ifx hi <= thresh then lo else c;
    t1: s32 = ifx thresh <= lo then hi else t0;
    return t1;
}

stbi__depth_scale_table := u8.[ 0, 0xff, 0x55, 0, 0x11, 0,0,0, 0x01 ];

// adds an extra all-255 alpha channel
// dest == src is legal
// img_n must be 1 or 3
stbi__create_png_alpha_expand8 :: (dest: *u8, src: *u8, x: u32, img_n: s32) {
    i: s32;
    // must process data backwards since we allow dest==src
    if img_n == 1 {
        i = cast(s32) x - 1;
        while i >= 0 {
            dest[i*2+1] = 255;
            dest[i*2+0] = src[i];
            i -= 1;
        }
    } else {
        assert(img_n == 3);
        i = cast(s32) x - 1;
        while i >= 0 {
            dest[i*4+3] = 255;
            dest[i*4+2] = src[i*3+2];
            dest[i*4+1] = src[i*3+1];
            dest[i*4+0] = src[i*3+0];
            i -= 1;
        }
    }
}

// create the png data from post-deflated data
stbi__create_png_image_raw :: (a: *stbi__png, raw_in: *u8, raw_len: u32, out_n: s32, x: u32, y: u32, depth: s32, color: s32) -> s32 {
    raw := raw_in;
    bytes: s32 = 1;
    if depth == 16 { bytes = 2; }
    s := a.s;
    i, j: u32;
    stride: u32 = x * cast(u32) out_n * cast(u32) bytes;
    img_len, img_width_bytes: u32;
    filter_buf: *u8;
    all_ok: s32 = 1;
    k: s32;
    img_n: s32 = s.img_n; // copy it into a local for later

    output_bytes: s32 = out_n * bytes;
    filter_bytes: s32 = img_n * bytes;
    width: s32 = cast(s32) x;

    assert(out_n == s.img_n || out_n == s.img_n + 1);
    a.out = cast(*u8) stbi__malloc_mad3(cast(s32) x, cast(s32) y, output_bytes, 0); // extra bytes to write off the end into
    if a.out == null return stbi__err("outofmem", "Out of memory");

    // note: error exits here don't need to clean up a->out individually,
    // stbi__do_png always does on error.
    if !stbi__mad3sizes_valid(img_n, cast(s32) x, depth, 7) return stbi__err("too large", "Corrupt PNG");
    img_width_bytes = (((cast(u32) img_n * x * cast(u32) depth) + 7) >> 3);
    if !stbi__mad2sizes_valid(cast(s32) img_width_bytes, cast(s32) y, cast(s32) img_width_bytes) return stbi__err("too large", "Corrupt PNG");
    img_len = (img_width_bytes + 1) * y;

    // we used to check for exact match between raw_len and img_len on non-interlaced PNGs,
    // but issue #276 reported a PNG in the wild that had extra data at the end (all zeros),
    // so just check for raw_len < img_len always.
    if raw_len < img_len return stbi__err("not enough pixels", "Corrupt PNG");

    // Allocate two scan lines worth of filter workspace buffer.
    filter_buf = cast(*u8) stbi__malloc_mad2(cast(s32) img_width_bytes, 2, 0);
    if filter_buf == null return stbi__err("outofmem", "Out of memory");

    // Filtering for low-bit-depth images
    if depth < 8 {
        filter_bytes = 1;
        width = cast(s32) img_width_bytes;
    }

    j = 0;
    while j < y {
        // cur/prior filter buffers alternate
        cur   := filter_buf + (j & 1) * img_width_bytes;
        prior := filter_buf + ((~j) & 1) * img_width_bytes;
        dest  := a.out + stride * j;
        nk: s32 = width * filter_bytes;
        filter: s32 = cast(s32) raw.*;
        raw += 1;

        // check filter type
        if filter > 4 {
            all_ok = stbi__err("invalid filter", "Corrupt PNG");
            break;
        }

        // if first row, use special filter that doesn't sample previous row
        if j == 0 { filter = cast(s32) first_row_filter[filter]; }

        // perform actual filtering
        if filter == {
          case STBI__F_none;
            memcpy(cur, raw, nk);

          case STBI__F_sub;
            memcpy(cur, raw, filter_bytes);
            k = filter_bytes;
            while k < nk {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + (cast(s32) cur[k - filter_bytes]));
                k += 1;
            }

          case STBI__F_up;
            k = 0;
            while k < nk {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + (cast(s32) prior[k]));
                k += 1;
            }

          case STBI__F_avg;
            k = 0;
            while k < filter_bytes {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + ((cast(s32) prior[k]) >> 1));
                k += 1;
            }
            k = filter_bytes;
            while k < nk {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + (((cast(s32) prior[k]) + (cast(s32) cur[k - filter_bytes])) >> 1));
                k += 1;
            }

          case STBI__F_paeth;
            k = 0;
            while k < filter_bytes {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + (cast(s32) prior[k])); // prior[k] == stbi__paeth(0,prior[k],0)
                k += 1;
            }
            k = filter_bytes;
            while k < nk {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + stbi__paeth(cast(s32) cur[k - filter_bytes], cast(s32) prior[k], cast(s32) prior[k - filter_bytes]));
                k += 1;
            }

          case STBI__F_avg_first;
            memcpy(cur, raw, filter_bytes);
            k = filter_bytes;
            while k < nk {
                cur[k] = stbi__bytecast((cast(s32) raw[k]) + ((cast(s32) cur[k - filter_bytes]) >> 1));
                k += 1;
            }
        }

        raw += nk;

        // expand decoded bits in cur to dest, also adding an extra alpha channel if desired
        if depth < 8 {
            scale: u8 = 1; // scale grayscale values to 0..255 range
            if color == 0 { scale = stbi__depth_scale_table[depth]; }
            inp  := cur;
            outp := dest;
            inb: u8 = 0;
            nsmp: u32 = x * cast(u32) img_n;

            // expand bits to bytes first
            if depth == 4 {
                i = 0;
                while i < nsmp {
                    if (i & 1) == 0 { inb = inp.*; inp += 1; }
                    outp.* = cast,trunc(u8) ((cast(s32) scale) * ((cast(s32) inb) >> 4));
                    outp += 1;
                    inb = cast,trunc(u8) ((cast(s32) inb) << 4);
                    i += 1;
                }
            } else if depth == 2 {
                i = 0;
                while i < nsmp {
                    if (i & 3) == 0 { inb = inp.*; inp += 1; }
                    outp.* = cast,trunc(u8) ((cast(s32) scale) * ((cast(s32) inb) >> 6));
                    outp += 1;
                    inb = cast,trunc(u8) ((cast(s32) inb) << 2);
                    i += 1;
                }
            } else {
                assert(depth == 1);
                i = 0;
                while i < nsmp {
                    if (i & 7) == 0 { inb = inp.*; inp += 1; }
                    outp.* = cast,trunc(u8) ((cast(s32) scale) * ((cast(s32) inb) >> 7));
                    outp += 1;
                    inb = cast,trunc(u8) ((cast(s32) inb) << 1);
                    i += 1;
                }
            }

            // insert alpha=255 values if desired
            if img_n != out_n {
                stbi__create_png_alpha_expand8(dest, dest, x, img_n);
            }
        } else if depth == 8 {
            if img_n == out_n {
                memcpy(dest, cur, cast(s64) (x * cast(u32) img_n));
            } else {
                stbi__create_png_alpha_expand8(dest, cur, x, img_n);
            }
        } else if depth == 16 {
            // convert the image data from big-endian to platform-native
            dest16 := cast(*u16) dest;
            nsmp: u32 = x * cast(u32) img_n;

            if img_n == out_n {
                i = 0;
                while i < nsmp {
                    dest16.* = cast(u16) (((cast(s32) cur[0]) << 8) | (cast(s32) cur[1]));
                    i += 1; dest16 += 1; cur += 2;
                }
            } else {
                assert(img_n + 1 == out_n);
                if img_n == 1 {
                    i = 0;
                    while i < x {
                        dest16[0] = cast(u16) (((cast(s32) cur[0]) << 8) | (cast(s32) cur[1]));
                        dest16[1] = 0xffff;
                        i += 1; dest16 += 2; cur += 2;
                    }
                } else {
                    assert(img_n == 3);
                    i = 0;
                    while i < x {
                        dest16[0] = cast(u16) (((cast(s32) cur[0]) << 8) | (cast(s32) cur[1]));
                        dest16[1] = cast(u16) (((cast(s32) cur[2]) << 8) | (cast(s32) cur[3]));
                        dest16[2] = cast(u16) (((cast(s32) cur[4]) << 8) | (cast(s32) cur[5]));
                        dest16[3] = 0xffff;
                        i += 1; dest16 += 4; cur += 6;
                    }
                }
            }
        }

        j += 1;
    }

    stbi__free(filter_buf);
    if all_ok == 0 return 0;

    return 1;
}

// Adam7 pass tables (C: local arrays xorig/yorig/xspc/yspc of stbi__create_png_image)
stbi__png_xorig := s32.[ 0,4,0,2,0,1,0 ];
stbi__png_yorig := s32.[ 0,0,4,0,2,0,1 ];
stbi__png_xspc  := s32.[ 8,8,4,4,2,2,1 ];
stbi__png_yspc  := s32.[ 8,8,8,4,4,2,2 ];

stbi__create_png_image :: (a: *stbi__png, image_data_in: *u8, image_data_len_in: u32, out_n: s32, depth: s32, color: s32, interlaced: s32) -> s32 {
    image_data     := image_data_in;
    image_data_len := image_data_len_in;
    bytes: s32 = 1;
    if depth == 16 { bytes = 2; }
    out_bytes: s32 = out_n * bytes;
    final: *u8;
    if interlaced == 0 return stbi__create_png_image_raw(a, image_data, image_data_len, out_n, a.s.img_x, a.s.img_y, depth, color);

    // de-interlacing
    final = cast(*u8) stbi__malloc_mad3(cast(s32) a.s.img_x, cast(s32) a.s.img_y, out_bytes, 0);
    if final == null return stbi__err("outofmem", "Out of memory");
    for p: 0..6 {
        i, j, x, y: s32;
        // pass1_x[4] = 0, pass1_x[5] = 1, pass1_x[12] = 1
        // C: (img_x - xorig[p] + xspc[p]-1) / xspc[p] in unsigned arithmetic; the terms are
        // reordered here so the intermediate never wraps (xspc[p]-1-xorig[p] >= 0 always).
        x = cast(s32) ((a.s.img_x + cast(u32) (stbi__png_xspc[p] - 1 - stbi__png_xorig[p])) / cast(u32) stbi__png_xspc[p]);
        y = cast(s32) ((a.s.img_y + cast(u32) (stbi__png_yspc[p] - 1 - stbi__png_yorig[p])) / cast(u32) stbi__png_yspc[p]);
        if x != 0 && y != 0 {
            img_len: u32 = ((((cast(u32) a.s.img_n * cast(u32) x * cast(u32) depth) + 7) >> 3) + 1) * cast(u32) y;
            if stbi__create_png_image_raw(a, image_data, image_data_len, out_n, cast(u32) x, cast(u32) y, depth, color) == 0 {
                stbi__free(final);
                return 0;
            }
            j = 0;
            while j < y {
                i = 0;
                while i < x {
                    out_y: s32 = j * stbi__png_yspc[p] + stbi__png_yorig[p];
                    out_x: s32 = i * stbi__png_xspc[p] + stbi__png_xorig[p];
                    memcpy(final + cast(u32) out_y * a.s.img_x * cast(u32) out_bytes + cast(u32) (out_x * out_bytes),
                           a.out + (j * x + i) * out_bytes, out_bytes);
                    i += 1;
                }
                j += 1;
            }
            stbi__free(a.out);
            image_data += img_len;
            image_data_len -= img_len;
        }
    }
    a.out = final;

    return 1;
}

stbi__compute_transparency :: (z: *stbi__png, tc: *u8, out_n: s32) -> s32 {
    s := z.s;
    i: u32;
    pixel_count: u32 = s.img_x * s.img_y;
    p := z.out;

    // compute color-based transparency, assuming we've
    // already got 255 as the alpha value in the output
    assert(out_n == 2 || out_n == 4);

    if out_n == 2 {
        i = 0;
        while i < pixel_count {
            if p[0] == tc[0] { p[1] = 0; } else { p[1] = 255; }
            p += 2;
            i += 1;
        }
    } else {
        i = 0;
        while i < pixel_count {
            if p[0] == tc[0] && p[1] == tc[1] && p[2] == tc[2] {
                p[3] = 0;
            }
            p += 4;
            i += 1;
        }
    }
    return 1;
}

stbi__compute_transparency16 :: (z: *stbi__png, tc: *u16, out_n: s32) -> s32 {
    s := z.s;
    i: u32;
    pixel_count: u32 = s.img_x * s.img_y;
    p := cast(*u16) z.out;

    // compute color-based transparency, assuming we've
    // already got 65535 as the alpha value in the output
    assert(out_n == 2 || out_n == 4);

    if out_n == 2 {
        i = 0;
        while i < pixel_count {
            if p[0] == tc[0] { p[1] = 0; } else { p[1] = 65535; }
            p += 2;
            i += 1;
        }
    } else {
        i = 0;
        while i < pixel_count {
            if p[0] == tc[0] && p[1] == tc[1] && p[2] == tc[2] {
                p[3] = 0;
            }
            p += 4;
            i += 1;
        }
    }
    return 1;
}

stbi__expand_png_palette :: (a: *stbi__png, palette: *u8, len: s32, pal_img_n: s32) -> s32 {
    i: u32;
    pixel_count: u32 = a.s.img_x * a.s.img_y;
    p, temp_out: *u8;
    orig := a.out;

    p = cast(*u8) stbi__malloc_mad2(cast(s32) pixel_count, pal_img_n, 0);
    if p == null return stbi__err("outofmem", "Out of memory");

    // between here and free(out) below, exitting would leak
    temp_out = p;

    if pal_img_n == 3 {
        i = 0;
        while i < pixel_count {
            n: s32 = (cast(s32) orig[i]) * 4;
            p[0] = palette[n  ];
            p[1] = palette[n+1];
            p[2] = palette[n+2];
            p += 3;
            i += 1;
        }
    } else {
        i = 0;
        while i < pixel_count {
            n: s32 = (cast(s32) orig[i]) * 4;
            p[0] = palette[n  ];
            p[1] = palette[n+1];
            p[2] = palette[n+2];
            p[3] = palette[n+3];
            p += 4;
            i += 1;
        }
    }
    stbi__free(a.out);
    a.out = temp_out;

    // STBI_NOTUSED(len);

    return 1;
}

stbi__unpremultiply_on_load_global: s32 = 0;
stbi__de_iphone_flag_global: s32 = 0;

#scope_export

stbi_set_unpremultiply_on_load :: (flag_true_if_should_unpremultiply: s32) {
    stbi__unpremultiply_on_load_global = flag_true_if_should_unpremultiply;
}

stbi_convert_iphone_png_to_rgb :: (flag_true_if_should_convert: s32) {
    stbi__de_iphone_flag_global = flag_true_if_should_convert;
}

#scope_module

// (STBI_THREAD_LOCAL variables -> plain module-scope globals)
stbi__unpremultiply_on_load_local: s32 = 0;
stbi__unpremultiply_on_load_set:   s32 = 0;
stbi__de_iphone_flag_local: s32 = 0;
stbi__de_iphone_flag_set:   s32 = 0;

#scope_export

stbi_set_unpremultiply_on_load_thread :: (flag_true_if_should_unpremultiply: s32) {
    stbi__unpremultiply_on_load_local = flag_true_if_should_unpremultiply;
    stbi__unpremultiply_on_load_set = 1;
}

stbi_convert_iphone_png_to_rgb_thread :: (flag_true_if_should_convert: s32) {
    stbi__de_iphone_flag_local = flag_true_if_should_convert;
    stbi__de_iphone_flag_set = 1;
}

#scope_module

// C macro: #define stbi__unpremultiply_on_load (set ? local : global)
stbi__unpremultiply_on_load :: () -> bool {
    if stbi__unpremultiply_on_load_set != 0 return stbi__unpremultiply_on_load_local != 0;
    return stbi__unpremultiply_on_load_global != 0;
}

// C macro: #define stbi__de_iphone_flag (set ? local : global)
stbi__de_iphone_flag :: () -> bool {
    if stbi__de_iphone_flag_set != 0 return stbi__de_iphone_flag_local != 0;
    return stbi__de_iphone_flag_global != 0;
}

stbi__de_iphone :: (z: *stbi__png) {
    s := z.s;
    i: u32;
    pixel_count: u32 = s.img_x * s.img_y;
    p := z.out;

    if s.img_out_n == 3 {  // convert bgr to rgb
        i = 0;
        while i < pixel_count {
            t := p[0];
            p[0] = p[2];
            p[2] = t;
            p += 3;
            i += 1;
        }
    } else {
        assert(s.img_out_n == 4);
        if stbi__unpremultiply_on_load() {
            // convert bgr to rgb and unpremultiply
            i = 0;
            while i < pixel_count {
                a := p[3];
                t := p[0];
                if a != 0 {
                    half: u8 = a / 2;
                    p[0] = cast,trunc(u8) (((cast(s32) p[2]) * 255 + (cast(s32) half)) / (cast(s32) a));
                    p[1] = cast,trunc(u8) (((cast(s32) p[1]) * 255 + (cast(s32) half)) / (cast(s32) a));
                    p[2] = cast,trunc(u8) (((cast(s32) t   ) * 255 + (cast(s32) half)) / (cast(s32) a));
                } else {
                    p[0] = p[2];
                    p[2] = t;
                }
                p += 4;
                i += 1;
            }
        } else {
            // convert bgr to rgb
            i = 0;
            while i < pixel_count {
                t := p[0];
                p[0] = p[2];
                p[2] = t;
                p += 4;
                i += 1;
            }
        }
    }
}

// #define STBI__PNG_TYPE(a,b,c,d)  (((unsigned) (a) << 24) + ((unsigned) (b) << 16) + ((unsigned) (c) << 8) + (unsigned) (d))
// Precomputed chunk type constants:
STBI__PNG_TYPE_CgBI : u32 : 0x43674249; // STBI__PNG_TYPE('C','g','B','I')
STBI__PNG_TYPE_IHDR : u32 : 0x49484452; // STBI__PNG_TYPE('I','H','D','R')
STBI__PNG_TYPE_PLTE : u32 : 0x504C5445; // STBI__PNG_TYPE('P','L','T','E')
STBI__PNG_TYPE_tRNS : u32 : 0x74524E53; // STBI__PNG_TYPE('t','R','N','S')
STBI__PNG_TYPE_IDAT : u32 : 0x49444154; // STBI__PNG_TYPE('I','D','A','T')
STBI__PNG_TYPE_IEND : u32 : 0x49454E44; // STBI__PNG_TYPE('I','E','N','D')

stbi__parse_png_file :: (z: *stbi__png, scan: s32, req_comp: s32) -> s32 {
    palette: [1024] u8;
    pal_img_n: u8 = 0;
    has_trans: u8 = 0;
    tc: [3] u8;          // {0,0,0}
    tc16: [3] u16;
    ioff: u32 = 0;
    idata_limit: u32 = 0;
    i: u32;
    pal_len: u32 = 0;
    first: s32 = 1;
    k: s32;
    interlace: s32 = 0;
    color: s32 = 0;
    s := z.s;

    z.expanded = null;
    z.idata = null;
    z.out = null;
    z.is_iphone = 0;

    if stbi__check_png_header(s) == 0 return 0;

    if scan == STBI__SCAN_type return 1;

    while true {
        c := stbi__get_chunk_header(s);
        if c.type == {
          case STBI__PNG_TYPE_CgBI;
            z.is_iphone = 1;
            stbi__skip(s, cast,no_check(s32) c.length);

          case STBI__PNG_TYPE_IHDR; {
            comp, filter: s32;
            if first == 0 return stbi__err("multiple IHDR", "Corrupt PNG");
            first = 0;
            if c.length != 13 return stbi__err("bad IHDR len", "Corrupt PNG");
            s.img_x = stbi__get32be(s);
            s.img_y = stbi__get32be(s);
            if s.img_y > cast(u32) STBI_MAX_DIMENSIONS return stbi__err("too large", "Very large image (corrupt?)");
            if s.img_x > cast(u32) STBI_MAX_DIMENSIONS return stbi__err("too large", "Very large image (corrupt?)");
            z.depth = cast(s32) stbi__get8(s);
            if z.depth != 1 && z.depth != 2 && z.depth != 4 && z.depth != 8 && z.depth != 16  return stbi__err("1/2/4/8/16-bit only", "PNG not supported: 1/2/4/8/16-bit only");
            color = cast(s32) stbi__get8(s);
            if color > 6 return stbi__err("bad ctype", "Corrupt PNG");
            if color == 3 && z.depth == 16 return stbi__err("bad ctype", "Corrupt PNG");
            if color == 3 {
                pal_img_n = 3;
            } else if (color & 1) != 0 {
                return stbi__err("bad ctype", "Corrupt PNG");
            }
            if z.depth < 8 && color != 0 && color != 3 return stbi__err("bad ctype", "Corrupt PNG");
            comp = cast(s32) stbi__get8(s);
            if comp != 0 return stbi__err("bad comp method", "Corrupt PNG");
            filter = cast(s32) stbi__get8(s);
            if filter != 0 return stbi__err("bad filter method", "Corrupt PNG");
            interlace = cast(s32) stbi__get8(s);
            if interlace > 1 return stbi__err("bad interlace method", "Corrupt PNG");
            if s.img_x == 0 || s.img_y == 0 return stbi__err("0-pixel image", "Corrupt PNG");
            if pal_img_n == 0 {
                // s->img_n = (color & 2 ? 3 : 1) + (color & 4 ? 1 : 0);
                img_n: s32 = 1;
                if (color & 2) != 0 { img_n = 3; }
                if (color & 4) != 0 { img_n += 1; }
                s.img_n = img_n;
                if ((cast(u32) 1) << 30) / s.img_x / cast(u32) s.img_n < s.img_y return stbi__err("too large", "Image too large to decode");
            } else {
                // if paletted, then pal_n is our final components, and
                // img_n is # components to decompress/filter.
                s.img_n = 1;
                if ((cast(u32) 1) << 30) / s.img_x / 4 < s.img_y return stbi__err("too large", "Corrupt PNG");
                memset(palette.data, 0, palette.count);
            }
            // even with SCAN_header, have to scan to see if we have a tRNS
          }

          case STBI__PNG_TYPE_PLTE;
            if first != 0 return stbi__err("first not IHDR", "Corrupt PNG");
            if c.length > 256*3 return stbi__err("invalid PLTE", "Corrupt PNG");
            pal_len = c.length / 3;
            if pal_len * 3 != c.length return stbi__err("invalid PLTE", "Corrupt PNG");
            i = 0;
            while i < pal_len {
                palette[i*4+0] = stbi__get8(s);
                palette[i*4+1] = stbi__get8(s);
                palette[i*4+2] = stbi__get8(s);
                palette[i*4+3] = 255;
                i += 1;
            }

          case STBI__PNG_TYPE_tRNS;
            if first != 0 return stbi__err("first not IHDR", "Corrupt PNG");
            if z.idata != null return stbi__err("tRNS after IDAT", "Corrupt PNG");
            if pal_img_n != 0 {
                if scan == STBI__SCAN_header { s.img_n = 4; return 1; }
                if pal_len == 0 return stbi__err("tRNS before PLTE", "Corrupt PNG");
                if c.length > pal_len return stbi__err("bad tRNS len", "Corrupt PNG");
                pal_img_n = 4;
                i = 0;
                while i < c.length {
                    palette[i*4+3] = stbi__get8(s);
                    i += 1;
                }
            } else {
                if (s.img_n & 1) == 0 return stbi__err("tRNS with alpha", "Corrupt PNG");
                if c.length != (cast(u32) s.img_n) * 2 return stbi__err("bad tRNS len", "Corrupt PNG");
                has_trans = 1;
                // non-paletted with tRNS = constant alpha. if header-scanning, we can stop now.
                if scan == STBI__SCAN_header { s.img_n += 1; return 1; }
                if z.depth == 16 {
                    k = 0;
                    while k < s.img_n && k < 3 { // extra loop test to suppress false GCC warning
                        tc16[k] = cast,trunc(u16) stbi__get16be(s); // copy the values as-is
                        k += 1;
                    }
                } else {
                    k = 0;
                    while k < s.img_n && k < 3 {
                        // C: (stbi_uc)(get16be & 255) * depth_scale_table[depth], promoted to int, stored truncated
                        tc[k] = cast,trunc(u8) ((stbi__get16be(s) & 255) * (cast(s32) stbi__depth_scale_table[z.depth])); // non 8-bit images will be larger
                        k += 1;
                    }
                }
            }

          case STBI__PNG_TYPE_IDAT;
            if first != 0 return stbi__err("first not IHDR", "Corrupt PNG");
            if pal_img_n != 0 && pal_len == 0 return stbi__err("no PLTE", "Corrupt PNG");
            if scan == STBI__SCAN_header {
                // header scan definitely stops at first IDAT
                if pal_img_n != 0 {
                    s.img_n = cast(s32) pal_img_n;
                }
                return 1;
            }
            if c.length > ((cast(u32) 1) << 30) return stbi__err("IDAT size limit", "IDAT section larger than 2^30 bytes");
            if !stbi__addsizes_valid(cast,no_check(s32) ioff, cast(s32) c.length) return 0;
            if ioff + c.length > idata_limit {
                idata_limit_old := idata_limit;
                p: *u8;
                if idata_limit == 0 {
                    if c.length > 4096 { idata_limit = c.length; } else { idata_limit = 4096; }
                }
                while ioff + c.length > idata_limit {
                    if idata_limit > 0x7FFF_FFFF / 2 return stbi__err("IDAT size limit", "Too much image data");  // INT_MAX/2
                    idata_limit *= 2;
                }
                // STBI_NOTUSED(idata_limit_old);
                p = cast(*u8) stbi__realloc_sized(z.idata, cast(s64) idata_limit_old, cast(s64) idata_limit);
                if p == null return stbi__err("outofmem", "Out of memory");
                z.idata = p;
            }
            if stbi__getn(s, z.idata + ioff, cast(s32) c.length) == 0 return stbi__err("outofdata", "Corrupt PNG");
            ioff += c.length;

          case STBI__PNG_TYPE_IEND; {
            raw_len, bpl: u32;
            if first != 0 return stbi__err("first not IHDR", "Corrupt PNG");
            if scan != STBI__SCAN_load return 1;
            if z.idata == null return stbi__err("no IDAT", "Corrupt PNG");
            // initial guess for decoded data size to avoid unnecessary reallocs
            bpl = (s.img_x * cast(u32) z.depth + 7) / 8; // bytes per line, per component
            raw_len = bpl * s.img_y * cast(u32) s.img_n /* pixels */ + s.img_y /* filter mode per row */;
            // C passes (int *) &raw_len as outlen; use an s32 temporary and copy it back.
            raw_len_out: s32 = 0;
            parse_header: s32 = 1;   // !z->is_iphone
            if z.is_iphone != 0 { parse_header = 0; }
            z.expanded = stbi_zlib_decode_malloc_guesssize_headerflag(z.idata, cast(s32) ioff, cast,no_check(s32) raw_len, *raw_len_out, parse_header);
            if z.expanded == null return 0; // zlib should set error
            raw_len = cast,no_check(u32) raw_len_out;
            stbi__free(z.idata); z.idata = null;
            if (req_comp == s.img_n + 1 && req_comp != 3 && pal_img_n == 0) || has_trans != 0 {
                s.img_out_n = s.img_n + 1;
            } else {
                s.img_out_n = s.img_n;
            }
            if stbi__create_png_image(z, z.expanded, raw_len, s.img_out_n, z.depth, color, interlace) == 0 return 0;
            if has_trans != 0 {
                if z.depth == 16 {
                    if stbi__compute_transparency16(z, tc16.data, s.img_out_n) == 0 return 0;
                } else {
                    if stbi__compute_transparency(z, tc.data, s.img_out_n) == 0 return 0;
                }
            }
            if z.is_iphone != 0 && stbi__de_iphone_flag() && s.img_out_n > 2 {
                stbi__de_iphone(z);
            }
            if pal_img_n != 0 {
                // pal_img_n == 3 or 4
                s.img_n = cast(s32) pal_img_n; // record the actual colors we had
                s.img_out_n = cast(s32) pal_img_n;
                if req_comp >= 3 { s.img_out_n = req_comp; }
                if stbi__expand_png_palette(z, palette.data, cast(s32) pal_len, s.img_out_n) == 0 return 0;
            } else if has_trans != 0 {
                // non-paletted image with tRNS -> source image has (constant) alpha
                s.img_n += 1;
            }
            stbi__free(z.expanded); z.expanded = null;
            // end of PNG chunk, read and skip CRC
            stbi__get32be(s);
            return 1;
          }

          case;
            // if critical, fail
            if first != 0 return stbi__err("first not IHDR", "Corrupt PNG");
            if (c.type & ((cast(u32) 1) << 29)) == 0 {
                return stbi__err("PNG chunk not known", "PNG not supported: unknown PNG chunk type");
            }
            stbi__skip(s, cast,no_check(s32) c.length);
        }
        // end of PNG chunk, read and skip CRC
        stbi__get32be(s);
    }
    return 0; // unreachable
}

stbi__do_png :: (p: *stbi__png, x: *s32, y: *s32, n: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    result: *void = null;
    if req_comp < 0 || req_comp > 4 return stbi__errpuc("bad req_comp", "Internal error");
    if stbi__parse_png_file(p, STBI__SCAN_load, req_comp) != 0 {
        if p.depth <= 8 {
            ri.bits_per_channel = 8;
        } else if p.depth == 16 {
            ri.bits_per_channel = 16;
        } else {
            return stbi__errpuc("bad bits_per_channel", "PNG not supported: unsupported color depth");
        }
        result = p.out;
        p.out = null;
        if req_comp != 0 && req_comp != p.s.img_out_n {
            if ri.bits_per_channel == 8 {
                result = stbi__convert_format(cast(*u8) result, p.s.img_out_n, req_comp, p.s.img_x, p.s.img_y);
            } else {
                result = stbi__convert_format16(cast(*u16) result, p.s.img_out_n, req_comp, p.s.img_x, p.s.img_y);
            }
            p.s.img_out_n = req_comp;
            if result == null return result;
        }
        x.* = cast(s32) p.s.img_x;
        y.* = cast(s32) p.s.img_y;
        if n != null { n.* = p.s.img_n; }
    }
    stbi__free(p.out);      p.out      = null;
    stbi__free(p.expanded); p.expanded = null;
    stbi__free(p.idata);    p.idata    = null;

    return result;
}

stbi__png_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    p: stbi__png;
    p.s = s;
    return stbi__do_png(*p, x, y, comp, req_comp, ri);
}

stbi__png_test :: (s: *stbi__context) -> s32 {
    r: s32;
    r = stbi__check_png_header(s);
    stbi__rewind(s);
    return r;
}

stbi__png_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    p: stbi__png;
    p.s = s;
    if stbi__parse_png_file(*p, STBI__SCAN_header, 0) == 0 {
        stbi__rewind(p.s);
        return 0;
    }
    res.type = STBI_type_png;
    res.x = cast(s32) p.s.img_x;
    res.y = cast(s32) p.s.img_y;
    res.comp = p.s.img_n;
    res.is_16_bit = 0;
    if p.depth == 16 { res.is_16_bit = 1; }
    res.is_iphone_png = p.is_iphone;
    return 1;
}
// =================================================================================================
// stb_image.h v2.34 -> Jai port
// Part: BMP, TGA and PSD loaders
//   (stbi__bmp_*, stbi__tga_*, stbi__psd_*; plus stbi__bmp_info / stbi__psd_info)
// =================================================================================================

#scope_module

// Microsoft/Windows BMP image

stbi__bmp_test_raw :: (s: *stbi__context) -> s32 {
    r: s32 = 0;
    sz: s32 = 0;
    if stbi__get8(s) != #char "B" return 0;
    if stbi__get8(s) != #char "M" return 0;
    stbi__get32le(s); // discard filesize
    stbi__get16le(s); // discard reserved
    stbi__get16le(s); // discard reserved
    stbi__get32le(s); // discard data offset
    sz = cast,no_check(s32) stbi__get32le(s);
    if sz == 12 || sz == 40 || sz == 56 || sz == 108 || sz == 124 {
        r = 1;
    } else {
        r = 0;
    }
    return r;
}

stbi__bmp_test :: (s: *stbi__context) -> s32 {
    r: s32 = stbi__bmp_test_raw(s);
    stbi__rewind(s);
    return r;
}


// returns 0..31 for the highest set bit
stbi__high_bit :: (z_in: u32) -> s32 {
    z := z_in;
    n: s32 = 0;
    if z == 0 return -1;
    if z >= 0x10000 { n += 16; z >>= 16; }
    if z >= 0x00100 { n +=  8; z >>=  8; }
    if z >= 0x00010 { n +=  4; z >>=  4; }
    if z >= 0x00004 { n +=  2; z >>=  2; }
    if z >= 0x00002 { n +=  1;/* >>=  1;*/ }
    return n;
}

stbi__bitcount :: (a_in: u32) -> s32 {
    a := a_in;
    a = (a & 0x55555555) + ((a >>  1) & 0x55555555); // max 2
    a = (a & 0x33333333) + ((a >>  2) & 0x33333333); // max 4
    a = (a + (a >> 4)) & 0x0f0f0f0f; // max 8 per 4, now 8 bits
    a = (a + (a >> 8)); // max 16 per 8 bits
    a = (a + (a >> 16)); // max 32 per 8 bits
    return cast(s32) (a & 0xff);
}

// static tables of stbi__shiftsigned
stbi__shiftsigned_mul_table := u32.[
    0,
    0xff/*0b11111111*/, 0x55/*0b01010101*/, 0x49/*0b01001001*/, 0x11/*0b00010001*/,
    0x21/*0b00100001*/, 0x41/*0b01000001*/, 0x81/*0b10000001*/, 0x01/*0b00000001*/
];
stbi__shiftsigned_shift_table := u32.[
    0, 0,0,1,0,2,4,6,0
];

// extract an arbitrarily-aligned N-bit value (N=bits)
// from v, and then make it 8-bits long and fractionally
// extend it to full full range.
stbi__shiftsigned :: (v_in: u32, shift: s32, bits: s32) -> s32 {
    v := v_in;
    if shift < 0 {
        v <<= -shift;
    } else {
        v >>= shift;
    }
    assert(v < 256);
    v >>= (8 - bits);
    assert(bits >= 0 && bits <= 8);
    return cast(s32) ((v * stbi__shiftsigned_mul_table[bits]) >> stbi__shiftsigned_shift_table[bits]);
}

stbi__bmp_data :: struct {
    bpp, offset, hsz: s32;
    mr, mg, mb, ma, all_a: u32;
    extra_read: s32;
}

stbi__bmp_set_mask_defaults :: (info: *stbi__bmp_data, compress: s32) -> s32 {
    // BI_BITFIELDS specifies masks explicitly, don't override
    if compress == 3 return 1;

    if compress == 0 {
        if info.bpp == 16 {
            info.mr = (cast(u32) 31) << 10;
            info.mg = (cast(u32) 31) <<  5;
            info.mb = (cast(u32) 31) <<  0;
            info.ma = 0;
        } else if info.bpp == 32 {
            info.mr = (cast(u32) 0xff) << 16;
            info.mg = (cast(u32) 0xff) <<  8;
            info.mb = (cast(u32) 0xff) <<  0;
            info.ma = 0; // BI_BITFIELDS BMPs can have alpha, but BI_RGB ones never do
            info.all_a = 0; // if all_a is 0 at end, then we loaded alpha channel but it was all 0
        } else {
            // otherwise, use defaults, which is all-0
            info.mr = 0;
            info.mg = 0;
            info.mb = 0;
            info.ma = 0;
        }
        return 1;
    }
    return 0; // error
}

// Returns null on error (error reason already set), non-null on success.
stbi__bmp_parse_header :: (s: *stbi__context, info: *stbi__bmp_data) -> *void {
    hsz: s32 = 0;
    if stbi__get8(s) != #char "B" || stbi__get8(s) != #char "M" return stbi__errpuc("not BMP", "Corrupt BMP");
    stbi__get32le(s); // discard filesize
    stbi__get16le(s); // discard reserved
    stbi__get16le(s); // discard reserved
    info.offset = cast,no_check(s32) stbi__get32le(s);
    hsz = cast,no_check(s32) stbi__get32le(s);
    info.hsz = hsz;
    info.mr = 0;
    info.mg = 0;
    info.mb = 0;
    info.ma = 0;
    info.extra_read = 14;

    if info.offset < 0 return stbi__errpuc("bad BMP", "bad BMP");

    if hsz != 12 && hsz != 40 && hsz != 56 && hsz != 108 && hsz != 124 return stbi__errpuc("unknown BMP", "BMP type not supported: unknown");
    if hsz == 12 {
        s.img_x = cast(u32) stbi__get16le(s);
        s.img_y = cast(u32) stbi__get16le(s);
    } else {
        s.img_x = stbi__get32le(s);
        s.img_y = stbi__get32le(s);
    }
    if stbi__get16le(s) != 1 return stbi__errpuc("bad BMP", "bad BMP");
    info.bpp = stbi__get16le(s);
    if hsz != 12 {
        compress: s32 = cast,no_check(s32) stbi__get32le(s);
        if compress == 1 || compress == 2 return stbi__errpuc("BMP RLE", "BMP type not supported: RLE");
        if compress >= 4 return stbi__errpuc("BMP JPEG/PNG", "BMP type not supported: unsupported compression"); // this includes PNG/JPEG modes
        if compress == 3 && info.bpp != 16 && info.bpp != 32 return stbi__errpuc("bad BMP", "bad BMP"); // bitfields requires 16 or 32 bits/pixel
        stbi__get32le(s); // discard sizeof
        stbi__get32le(s); // discard hres
        stbi__get32le(s); // discard vres
        stbi__get32le(s); // discard colorsused
        stbi__get32le(s); // discard max important
        if hsz == 40 { // BITMAPINFOHEADER
            if info.bpp == 16 || info.bpp == 32 {
                if compress == 0 {
                    stbi__bmp_set_mask_defaults(info, compress);
                } else if compress == 3 {
                    info.mr = stbi__get32le(s);
                    info.mg = stbi__get32le(s);
                    info.mb = stbi__get32le(s);
                    info.extra_read += 12;
                    // not documented, but generated by photoshop and handled by mspaint
                    if info.mr == info.mg && info.mg == info.mb {
                        // ?!?!?
                        return stbi__errpuc("bad BMP", "bad BMP");
                    }
                } else {
                    return stbi__errpuc("bad BMP", "bad BMP");
                }
            }
        } else {
            // V3/V4/V5 header
            if hsz != 56 && hsz != 108 && hsz != 124 return stbi__errpuc("bad BMP", "bad BMP");
            info.mr = stbi__get32le(s);
            info.mg = stbi__get32le(s);
            info.mb = stbi__get32le(s);
            info.ma = stbi__get32le(s);
            if compress != 3 { // override mr/mg/mb unless in BI_BITFIELDS mode, as per docs
                stbi__bmp_set_mask_defaults(info, compress);
            }
            if hsz >= 108 {
                stbi__get32le(s); // discard color space
                for 0..11 {
                    stbi__get32le(s); // discard color space parameters
                }
            }
            if hsz == 124 {
                stbi__get32le(s); // discard rendering intent
                stbi__get32le(s); // discard offset of profile data
                stbi__get32le(s); // discard size of profile data
                stbi__get32le(s); // discard reserved
            }
        }
    }
    return cast(*void) 1;
}


stbi__bmp_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    out: *u8;
    mr: u32 = 0;
    mg: u32 = 0;
    mb: u32 = 0;
    ma: u32 = 0;
    all_a: u32 = 0;
    pal: [256][4] u8 = ---;
    psize: s32 = 0;
    width: s32 = 0;
    flip_vertically: bool;
    pad: s32 = 0;
    target: s32 = 0;
    bytes_read_so_far: s32 = 0;
    info: stbi__bmp_data;
    // STBI_NOTUSED(ri);

    info.all_a = 255;
    if stbi__bmp_parse_header(s, *info) == null return null; // error code already set

    if s.img_y > cast(u32) STBI_MAX_DIMENSIONS || (cast,no_check(s32) s.img_y) < -(cast(s32) STBI_MAX_DIMENSIONS) || s.img_y == 0 ||
       s.img_x > cast(u32) STBI_MAX_DIMENSIONS || s.img_x == 0 {
        return stbi__errpuc("bad size", "Invalid image dimensions (corrupt?)");
    }

    flip_vertically = (cast,no_check(s32) s.img_y) > 0;
    // s->img_y = abs((int) s->img_y);
    img_y_signed: s32 = cast,no_check(s32) s.img_y;
    if img_y_signed < 0 { img_y_signed = -img_y_signed; }
    s.img_y = cast(u32) img_y_signed;

    mr = info.mr;
    mg = info.mg;
    mb = info.mb;
    ma = info.ma;
    all_a = info.all_a;

    bytes_read_so_far = info.hsz + info.extra_read;
    if info.offset < bytes_read_so_far return stbi__errpuc("bad header", "Corrupt BMP");

    if info.hsz == 12 {
        if info.bpp < 24 {
            psize = (info.offset - bytes_read_so_far) / 3;
        }
    } else {
        if info.bpp < 16 {
            psize = (info.offset - bytes_read_so_far) >> 2;
        }
    }
    if psize == 0 {
        // accept some number of extra bytes after the header, but if the offset points either to before
        // the header ends or implies a large amount of extra data, reject the file as malformed
        header_limit: s32 = 1024; // max we actually read is below 256 bytes currently.
        extra_data_limit: s32 = 256*4; // what ordinarily goes here is a palette; 256 entries*4 bytes is its max size.
        if bytes_read_so_far <= 0 || bytes_read_so_far > header_limit {
            return stbi__errpuc("bad header", "Corrupt BMP");
        }
        // we established that bytes_read_so_far is positive and sensible.
        // the first half of this test rejects offsets that are either too small positives, or
        // negative, and guarantees that info.offset >= bytes_read_so_far > 0. this in turn
        // ensures the number computed in the second half of the test can't overflow.
        if info.offset < bytes_read_so_far || info.offset - bytes_read_so_far > extra_data_limit {
            return stbi__errpuc("bad offset", "Corrupt BMP");
        } else {
            stbi__skip(s, info.offset - bytes_read_so_far);
        }
    }

    if info.bpp == 24 && ma == 0xff000000 {
        s.img_n = 3;
    } else if ma != 0 {
        s.img_n = 4;
    } else {
        s.img_n = 3;
    }
    if req_comp != 0 && req_comp >= 3 { // we can directly decode 3 or 4
        target = req_comp;
    } else {
        target = s.img_n; // if they want monochrome, we'll post-convert
    }

    // sanity-check size
    if !stbi__mad3sizes_valid(target, cast(s32) s.img_x, cast(s32) s.img_y, 0) return stbi__errpuc("too large", "Corrupt BMP");

    out = cast(*u8) stbi__malloc_mad3(target, cast(s32) s.img_x, cast(s32) s.img_y, 0);
    if out == null return stbi__errpuc("outofmem", "Out of memory");
    if info.bpp < 16 {
        z: s32 = 0;
        if psize == 0 || psize > 256 { stbi__free(out); return stbi__errpuc("invalid", "Corrupt BMP"); }
        memset(pal.data, 0, 256 * 4);
        for i: 0..psize-1 {
            pal[i][2] = stbi__get8(s);
            pal[i][1] = stbi__get8(s);
            pal[i][0] = stbi__get8(s);
            if info.hsz != 12 { stbi__get8(s); }
            pal[i][3] = 255;
        }
        pal_entry_size: s32 = 4;
        if info.hsz == 12 { pal_entry_size = 3; }
        stbi__skip(s, info.offset - info.extra_read - info.hsz - psize * pal_entry_size);
        if info.bpp == 1 {
            width = cast(s32) ((s.img_x + 7) >> 3);
        } else if info.bpp == 4 {
            width = cast(s32) ((s.img_x + 1) >> 1);
        } else if info.bpp == 8 {
            width = cast(s32) s.img_x;
        } else {
            stbi__free(out);
            return stbi__errpuc("bad bpp", "Corrupt BMP");
        }
        pad = (-width) & 3;
        if info.bpp == 1 {
            for j: 0..(cast(s32) s.img_y) - 1 {
                bit_offset: s32 = 7;
                v: s32 = stbi__get8(s);
                for i: 0..(cast(s32) s.img_x) - 1 {
                    color: s32 = (v >> bit_offset) & 0x1;
                    out[z] = pal[color][0]; z += 1;
                    out[z] = pal[color][1]; z += 1;
                    out[z] = pal[color][2]; z += 1;
                    if target == 4 { out[z] = 255; z += 1; }
                    if cast(s32) i + 1 == cast(s32) s.img_x break;
                    bit_offset -= 1;
                    if bit_offset < 0 {
                        bit_offset = 7;
                        v = stbi__get8(s);
                    }
                }
                stbi__skip(s, pad);
            }
        } else {
            for j: 0..(cast(s32) s.img_y) - 1 {
                i: s32 = 0;
                while i < cast(s32) s.img_x {
                    v: s32 = stbi__get8(s);
                    v2: s32 = 0;
                    if info.bpp == 4 {
                        v2 = v & 15;
                        v >>= 4;
                    }
                    out[z] = pal[v][0]; z += 1;
                    out[z] = pal[v][1]; z += 1;
                    out[z] = pal[v][2]; z += 1;
                    if target == 4 { out[z] = 255; z += 1; }
                    if i + 1 == cast(s32) s.img_x break;
                    if info.bpp == 8 {
                        v = stbi__get8(s);
                    } else {
                        v = v2;
                    }
                    out[z] = pal[v][0]; z += 1;
                    out[z] = pal[v][1]; z += 1;
                    out[z] = pal[v][2]; z += 1;
                    if target == 4 { out[z] = 255; z += 1; }
                    i += 2;
                }
                stbi__skip(s, pad);
            }
        }
    } else {
        rshift: s32 = 0;
        gshift: s32 = 0;
        bshift: s32 = 0;
        ashift: s32 = 0;
        rcount: s32 = 0;
        gcount: s32 = 0;
        bcount: s32 = 0;
        acount: s32 = 0;
        z: s32 = 0;
        easy: s32 = 0;
        alpha_override: u8 = 0;
        // psize is 0, already skipped to line data above
        if info.bpp == 24 {
            width = 3 * cast(s32) s.img_x;
        } else if info.bpp == 16 {
            width = 2 * cast(s32) s.img_x;
        } else { /* bpp = 32 and pad = 0 */
            width = 0;
        }
        pad = (-width) & 3;
        if info.bpp == 24 {
            easy = 1;
        } else if info.bpp == 32 {
            if info.hsz < 56 { // before v3 header, no real alpha support, so treat alpha as not present
                ma = 0;
            }
            if mb == 0xff && mg == 0xff00 && mr == 0x00ff0000 && (ma == 0xff000000 || ma == 0) {
                easy = 2;
                if ma != 0 {
                    alpha_override = 0;
                } else {
                    alpha_override = 255;
                }
            }
        }
        if easy == 0 {
            if mr == 0 || mg == 0 || mb == 0 { stbi__free(out); return stbi__errpuc("bad masks", "Corrupt BMP"); }
            // right shift amt to put high bit in position #7
            rshift = stbi__high_bit(mr) - 7; rcount = stbi__bitcount(mr);
            gshift = stbi__high_bit(mg) - 7; gcount = stbi__bitcount(mg);
            bshift = stbi__high_bit(mb) - 7; bcount = stbi__bitcount(mb);
            ashift = stbi__high_bit(ma) - 7; acount = stbi__bitcount(ma);
            if rcount > 8 || gcount > 8 || bcount > 8 || acount > 8 { stbi__free(out); return stbi__errpuc("bad masks", "Corrupt BMP"); }
        }
        for j: 0..(cast(s32) s.img_y) - 1 {
            if easy != 0 {
                for i: 0..(cast(s32) s.img_x) - 1 {
                    a: u8;
                    out[z+2] = stbi__get8(s);
                    out[z+1] = stbi__get8(s);
                    out[z+0] = stbi__get8(s);
                    z += 3;
                    if easy == 2 {
                        a = stbi__get8(s) | alpha_override;
                    } else {
                        a = 255;
                    }
                    all_a |= cast(u32) a;
                    if target == 4 { out[z] = a; z += 1; }
                }
            } else {
                bpp: s32 = info.bpp;
                for i: 0..(cast(s32) s.img_x) - 1 {
                    v: u32;
                    if bpp == 16 {
                        v = cast(u32) stbi__get16le(s);
                    } else {
                        v = stbi__get32le(s);
                    }
                    a: u32;
                    out[z] = stbi__bytecast(stbi__shiftsigned(v & mr, rshift, rcount)); z += 1;
                    out[z] = stbi__bytecast(stbi__shiftsigned(v & mg, gshift, gcount)); z += 1;
                    out[z] = stbi__bytecast(stbi__shiftsigned(v & mb, bshift, bcount)); z += 1;
                    if ma != 0 {
                        a = cast(u32) stbi__shiftsigned(v & ma, ashift, acount);
                    } else {
                        a = 255;
                    }
                    all_a |= a;
                    if target == 4 { out[z] = stbi__bytecast(cast(s32) a); z += 1; }
                }
            }
            stbi__skip(s, pad);
        }
    }

    // if alpha channel is all 0s, replace with all 255s
    if target == 4 && all_a == 0 {
        i: s32 = (cast(s32) (4 * s.img_x * s.img_y)) - 1;
        while i >= 0 {
            out[i] = 255;
            i -= 4;
        }
    }

    if flip_vertically {
        stbi__vertical_flip(out, cast(s32) s.img_x, cast(s32) s.img_y, target);
    }

    if req_comp != 0 && req_comp != target {
        out = stbi__convert_format(out, target, req_comp, s.img_x, s.img_y);
        if out == null return out; // stbi__convert_format frees input on failure
    }

    x.* = cast(s32) s.img_x;
    y.* = cast(s32) s.img_y;
    if comp != null { comp.* = s.img_n; }
    return out;
}

stbi__bmp_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    p: *void;
    info: stbi__bmp_data;

    info.all_a = 255;
    p = stbi__bmp_parse_header(s, *info);
    if p == null {
        stbi__rewind(s);
        return 0;
    }
    res.type = STBI_type_bmp;
    res.x = cast,no_check(s32) s.img_x;
    res.y = cast,no_check(s32) s.img_y;
    if info.bpp == 24 && info.ma == 0xff000000 {
        res.comp = 3;
    } else if info.ma != 0 {
        res.comp = 4;
    } else {
        res.comp = 3;
    }
    return 1;
}

// Targa Truevision - TGA
// by Jonathan Dummer

// returns STBI_rgb or whatever, 0 on error
stbi__tga_get_comp :: (bits_per_pixel: s32, is_grey: s32, is_rgb16: *s32) -> s32 {
    // only RGB or RGBA (incl. 16bit) or grey allowed
    if is_rgb16 != null { is_rgb16.* = 0; }
    if is_grey != 0 && bits_per_pixel == 16 return STBI_grey_alpha;
    if bits_per_pixel == 15 || bits_per_pixel == 16 {
        if is_rgb16 != null { is_rgb16.* = 1; }
        return STBI_rgb;
    }

    if bits_per_pixel == {
        case 8;  return STBI_grey;
        case 24; return STBI_rgb;
        case 32; return STBI_rgb_alpha;
    }
    return 0; // default
}

stbi__tga_info_impl :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32) -> s32 {
    tga_w: s32 = 0;
    tga_h: s32 = 0;
    tga_comp: s32 = 0;
    tga_image_type: s32 = 0;
    tga_bits_per_pixel: s32 = 0;
    tga_colormap_bpp: s32 = 0;
    sz: s32 = 0;
    tga_colormap_type: s32 = 0;
    stbi__get8(s);                     // discard Offset
    tga_colormap_type = stbi__get8(s); // colormap type
    if tga_colormap_type > 1 return 0; // only RGB/indexed allowed
    tga_image_type = stbi__get8(s); // image type
    if tga_colormap_type == 1 { // colormapped (paletted) image
        if tga_image_type != 1 && tga_image_type != 9 return 0;
        stbi__skip(s, 4);       // skip index of first colormap entry and number of entries
        sz = stbi__get8(s);    //   check bits per palette color entry
        if sz != 8 && sz != 15 && sz != 16 && sz != 24 && sz != 32 return 0;
        stbi__skip(s, 4);       // skip image x and y origin
        tga_colormap_bpp = sz;
    } else { // "normal" image w/o colormap - only RGB or grey allowed, +/- RLE
        if tga_image_type != 2 && tga_image_type != 3 && tga_image_type != 10 && tga_image_type != 11 {
            return 0; // only RGB or grey allowed, +/- RLE
        }
        stbi__skip(s, 9); // skip colormap specification and image x/y origin
        tga_colormap_bpp = 0;
    }
    tga_w = stbi__get16le(s);
    tga_h = stbi__get16le(s);
    if tga_w < 1 || tga_h < 1 return 0;
    tga_bits_per_pixel = stbi__get8(s); // bits per pixel
    stbi__get8(s); // ignore alpha bits
    if tga_colormap_bpp != 0 {
        // only support 8- and 16-bit indexes for colormaps
        if tga_bits_per_pixel != 8 && tga_bits_per_pixel != 16 return 0;
        tga_comp = stbi__tga_get_comp(tga_colormap_bpp, 0, null);
    } else {
        is_grey: s32 = 0;
        if tga_image_type == 3 || tga_image_type == 11 { is_grey = 1; }
        tga_comp = stbi__tga_get_comp(tga_bits_per_pixel, is_grey, null);
    }
    if tga_comp == 0 return 0;
    if x != null { x.* = tga_w; }
    if y != null { y.* = tga_h; }
    if comp != null { comp.* = tga_comp; }
    return 1;                   // seems to have passed everything
}

stbi__tga_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    if stbi__tga_info_impl(s, *res.x, *res.y, *res.comp) == 0 {
        stbi__rewind(s);
        return 0;
    }
    res.type = STBI_type_tga;
    return 1;
}

stbi__tga_test :: (s: *stbi__context) -> s32 {
    res: s32 = stbi__tga_info_impl(s, null, null, null);
    stbi__rewind(s);
    return res;
}

// read 16bit value and convert to 24bit RGB
stbi__tga_read_rgb16 :: (s: *stbi__context, out: *u8) {
    px: u16 = cast(u16) stbi__get16le(s);
    fiveBitMask: u16 = 31;
    // we have 3 channels with 5bits each
    r: s32 = cast(s32) ((px >> 10) & fiveBitMask);
    g: s32 = cast(s32) ((px >> 5) & fiveBitMask);
    b: s32 = cast(s32) (px & fiveBitMask);
    // Note that this saves the data in RGB(A) order, so it doesn't need to be swapped later
    out[0] = cast,trunc(u8) ((r * 255) / 31);
    out[1] = cast,trunc(u8) ((g * 255) / 31);
    out[2] = cast,trunc(u8) ((b * 255) / 31);

    // some people claim that the most significant bit might be used for alpha
    // (possibly if an alpha-bit is set in the "image descriptor byte")
    // but that only made 16bit test images completely translucent..
    // so let's treat all 15 and 16bit TGAs as RGB with no alpha.
}

stbi__tga_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    // read in the TGA header
    tga_offset: s32 = stbi__get8(s);
    tga_indexed: s32 = stbi__get8(s);
    tga_image_type: s32 = stbi__get8(s);
    tga_is_RLE: s32 = 0;
    tga_palette_start: s32 = stbi__get16le(s);
    tga_palette_len: s32 = stbi__get16le(s);
    tga_palette_bits: s32 = stbi__get8(s);
    tga_x_origin: s32 = stbi__get16le(s);
    tga_y_origin: s32 = stbi__get16le(s);
    tga_width: s32 = stbi__get16le(s);
    tga_height: s32 = stbi__get16le(s);
    tga_bits_per_pixel: s32 = stbi__get8(s);
    tga_comp: s32 = 0;
    tga_rgb16: s32 = 0;
    tga_desc: s32 = stbi__get8(s);
    //   image data
    tga_data: *u8;
    tga_palette: *u8 = null;
    raw_data: [4] u8; // = {0,0,0,0}
    RLE_count: s32 = 0;
    RLE_repeating: s32 = 0;
    read_next_pixel: s32 = 1;
    // STBI_NOTUSED(ri);

    if tga_width > cast(s32) STBI_MAX_DIMENSIONS || tga_height > cast(s32) STBI_MAX_DIMENSIONS return stbi__errpuc("too large", "Very large image (corrupt?)");
    if tga_width == 0 || tga_height == 0 return stbi__errpuc("zero size", "Zero-size image");

    //   do a tiny bit of precessing
    if tga_image_type >= 8 {
        tga_image_type -= 8;
        tga_is_RLE = 1;
    }

    //   If I'm paletted, then I'll use the number of bits from the palette
    if tga_indexed != 0 {
        tga_comp = stbi__tga_get_comp(tga_palette_bits, 0, *tga_rgb16);
    } else {
        is_grey: s32 = 0;
        if tga_image_type == 3 { is_grey = 1; }
        tga_comp = stbi__tga_get_comp(tga_bits_per_pixel, is_grey, *tga_rgb16);
    }

    if tga_comp == 0 return stbi__errpuc("bad format", "Can't find out TGA pixelformat"); // shouldn't really happen, stbi__tga_test() should have ensured basic consistency

    //   tga info
    x.* = tga_width;
    y.* = tga_height;
    if comp != null { comp.* = tga_comp; }

    if !stbi__mad3sizes_valid(tga_width, tga_height, tga_comp, 0) return stbi__errpuc("too large", "Corrupt TGA");

    tga_data = cast(*u8) stbi__malloc_mad3(tga_width, tga_height, tga_comp, 0);
    if tga_data == null return stbi__errpuc("outofmem", "Out of memory");

    // skip to the data's starting position (offset usually = 0)
    stbi__skip(s, tga_offset);

    if tga_indexed == 0 && tga_is_RLE == 0 && tga_rgb16 == 0 {
        for i: 0..tga_height-1 {
            tga_row: *u8 = tga_data + (cast(s32) i) * tga_width * tga_comp;
            if stbi__getn(s, tga_row, tga_width * tga_comp) == 0 {
                stbi__free(tga_data);
                return stbi__errpuc("premature EOF", "Corrupt TGA");
            }
        }
    } else {
        //   do I need to load a palette?
        if tga_indexed != 0 {
            if tga_palette_len == 0 {  /* you have to have at least one entry! */
                stbi__free(tga_data);
                return stbi__errpuc("bad palette", "Corrupt TGA");
            }

            stbi__skip(s, tga_palette_start);
            tga_palette = cast(*u8) stbi__malloc_mad2(tga_palette_len, tga_comp, 0);
            if tga_palette == null {
                stbi__free(tga_data);
                return stbi__errpuc("outofmem", "Out of memory");
            }
            if tga_rgb16 != 0 {
                pal_entry: *u8 = tga_palette;
                assert(tga_comp == STBI_rgb);
                for 0..tga_palette_len-1 {
                    stbi__tga_read_rgb16(s, pal_entry);
                    pal_entry += tga_comp;
                }
            } else if stbi__getn(s, tga_palette, tga_palette_len * tga_comp) == 0 {
                stbi__free(tga_data);
                stbi__free(tga_palette);
                return stbi__errpuc("bad palette", "Corrupt TGA");
            }
        }
        //   load the data
        pixel_index: s32 = 0;
        while pixel_index < tga_width * tga_height {
            //   if I'm in RLE mode, do I need to get a RLE stbi__pngchunk?
            if tga_is_RLE != 0 {
                if RLE_count == 0 {
                    //   yep, get the next byte as a RLE command
                    RLE_cmd: s32 = stbi__get8(s);
                    RLE_count = 1 + (RLE_cmd & 127);
                    RLE_repeating = RLE_cmd >> 7;
                    read_next_pixel = 1;
                } else if RLE_repeating == 0 {
                    read_next_pixel = 1;
                }
            } else {
                read_next_pixel = 1;
            }
            //   OK, if I need to read a pixel, do it now
            if read_next_pixel != 0 {
                //   load however much data we did have
                if tga_indexed != 0 {
                    // read in index, then perform the lookup
                    pal_idx: s32 = 0;
                    if tga_bits_per_pixel == 8 {
                        pal_idx = stbi__get8(s);
                    } else {
                        pal_idx = stbi__get16le(s);
                    }
                    if pal_idx >= tga_palette_len {
                        // invalid index
                        pal_idx = 0;
                    }
                    pal_idx *= tga_comp;
                    for j: 0..tga_comp-1 {
                        raw_data[j] = tga_palette[pal_idx + cast(s32) j];
                    }
                } else if tga_rgb16 != 0 {
                    assert(tga_comp == STBI_rgb);
                    stbi__tga_read_rgb16(s, raw_data.data);
                } else {
                    //   read in the data raw
                    for j: 0..tga_comp-1 {
                        raw_data[j] = stbi__get8(s);
                    }
                }
                //   clear the reading flag for the next pixel
                read_next_pixel = 0;
            } // end of reading a pixel

            // copy data
            for j: 0..tga_comp-1 {
                tga_data[pixel_index * tga_comp + cast(s32) j] = raw_data[j];
            }

            //   in case we're in RLE mode, keep counting down
            RLE_count -= 1;

            pixel_index += 1;
        }
        //   clear my palette, if I had one
        if tga_palette != null {
            stbi__free(tga_palette);
        }
    }

    // horizontal flip if required
    if (tga_desc & 0x10) != 0 {
        for i: 0..tga_height-1 {
            row: *u8 = tga_data + (cast(s32) i) * tga_width * tga_comp;
            for j: 0..(tga_width / 2) - 1 {
                p: *u8 = row + (cast(s32) j) * tga_comp;
                q: *u8 = row + (tga_width - 1 - cast(s32) j) * tga_comp;
                for k: 0..tga_comp-1 {
                    t: u8 = p[k];
                    p[k] = q[k];
                    q[k] = t;
                }
            }
        }
    }

    // vertical flip if required
    if (tga_desc & 0x20) == 0 {
        stbi__vertical_flip(tga_data, tga_width, tga_height, tga_comp);
    }

    // swap RGB - if the source data was RGB16, it already is in the right order
    if tga_comp >= 3 && tga_rgb16 == 0 {
        tga_pixel: *u8 = tga_data;
        for 0..tga_width * tga_height - 1 {
            temp: u8 = tga_pixel[0];
            tga_pixel[0] = tga_pixel[2];
            tga_pixel[2] = temp;
            tga_pixel += tga_comp;
        }
    }

    // convert to target component count
    if req_comp != 0 && req_comp != tga_comp {
        tga_data = stbi__convert_format(tga_data, tga_comp, req_comp, cast(u32) tga_width, cast(u32) tga_height);
    }

    // these were just read for the side effect
    // STBI_NOTUSED(tga_palette_bits);
    // STBI_NOTUSED(tga_x_origin);
    // STBI_NOTUSED(tga_y_origin);

    //   OK, done
    return tga_data;
}

// *************************************************************************************************
// Photoshop PSD loader -- PD by Thatcher Ulrich, integration by Nicolas Schulz, tweaked by STB

stbi__psd_test :: (s: *stbi__context) -> s32 {
    r: s32 = 0;
    if stbi__get32be(s) == 0x38425053 { r = 1; }
    stbi__rewind(s);
    return r;
}

stbi__psd_decode_rle :: (s: *stbi__context, p_in: *u8, pixelCount: s32) -> s32 {
    p := p_in;
    count: s32 = 0;
    nleft: s32 = 0;
    len: s32 = 0;

    count = 0;
    while true {
        nleft = pixelCount - count;
        if nleft <= 0 break;
        len = stbi__get8(s);
        if len == 128 {
            // No-op.
        } else if len < 128 {
            // Copy next len+1 bytes literally.
            len += 1;
            if len > nleft return 0; // corrupt data
            count += len;
            while len != 0 {
                p.* = stbi__get8(s);
                p += 4;
                len -= 1;
            }
        } else if len > 128 {
            val: u8;
            // Next -len+1 bytes in the dest are replicated from next source byte.
            // (Interpret len as a negative 8-bit int.)
            len = 257 - len;
            if len > nleft return 0; // corrupt data
            val = stbi__get8(s);
            count += len;
            while len != 0 {
                p.* = val;
                p += 4;
                len -= 1;
            }
        }
    }

    return 1;
}

stbi__psd_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info, bpc: s32) -> *void {
    pixelCount: s32 = 0;
    channelCount: s32 = 0;
    compression: s32 = 0;
    bitdepth: s32 = 0;
    w: s32 = 0;
    h: s32 = 0;
    out: *u8;
    // STBI_NOTUSED(ri);

    // Check identifier
    if stbi__get32be(s) != 0x38425053 return stbi__errpuc("not PSD", "Corrupt PSD image"); // "8BPS"

    // Check file type version.
    if stbi__get16be(s) != 1 return stbi__errpuc("wrong version", "Unsupported version of PSD image");

    // Skip 6 reserved bytes.
    stbi__skip(s, 6);

    // Read the number of channels (R, G, B, A, etc).
    channelCount = stbi__get16be(s);
    if channelCount < 0 || channelCount > 16 return stbi__errpuc("wrong channel count", "Unsupported number of channels in PSD image");

    // Read the rows and columns of the image.
    h = cast,no_check(s32) stbi__get32be(s);
    w = cast,no_check(s32) stbi__get32be(s);

    if h > cast(s32) STBI_MAX_DIMENSIONS return stbi__errpuc("too large", "Very large image (corrupt?)");
    if w > cast(s32) STBI_MAX_DIMENSIONS return stbi__errpuc("too large", "Very large image (corrupt?)");

    // Make sure the depth is 8 bits.
    bitdepth = stbi__get16be(s);
    if bitdepth != 8 && bitdepth != 16 return stbi__errpuc("unsupported bit depth", "PSD bit depth is not 8 or 16 bit");

    // Make sure the color mode is RGB.
    // Valid options are:
    //   0: Bitmap
    //   1: Grayscale
    //   2: Indexed color
    //   3: RGB color
    //   4: CMYK color
    //   7: Multichannel
    //   8: Duotone
    //   9: Lab color
    if stbi__get16be(s) != 3 return stbi__errpuc("wrong color format", "PSD is not in RGB color format");

    // Skip the Mode Data.  (It's the palette for indexed color; other info for other modes.)
    stbi__skip(s, cast,no_check(s32) stbi__get32be(s));

    // Skip the image resources.  (resolution, pen tool paths, etc)
    stbi__skip(s, cast,no_check(s32) stbi__get32be(s));

    // Skip the reserved data.
    stbi__skip(s, cast,no_check(s32) stbi__get32be(s));

    // Find out if the data is compressed.
    // Known values:
    //   0: no compression
    //   1: RLE compressed
    compression = stbi__get16be(s);
    if compression > 1 return stbi__errpuc("bad compression", "PSD has an unknown compression format");

    // Check size
    if !stbi__mad3sizes_valid(4, w, h, 0) return stbi__errpuc("too large", "Corrupt PSD");

    // Create the destination image.

    if compression == 0 && bitdepth == 16 && bpc == 16 {
        out = cast(*u8) stbi__malloc_mad3(8, w, h, 0);
        ri.bits_per_channel = 16;
    } else {
        out = cast(*u8) stbi__malloc(4 * w * h);
    }

    if out == null return stbi__errpuc("outofmem", "Out of memory");
    pixelCount = w * h;

    // Initialize the data to zero.
    //memset( out, 0, pixelCount * 4 );

    // Finally, the image data.
    if compression != 0 {
        // RLE as used by .PSD and .TIFF
        // Loop until you get the number of unpacked bytes you are expecting:
        //     Read the next source byte into n.
        //     If n is between 0 and 127 inclusive, copy the next n+1 bytes literally.
        //     Else if n is between -127 and -1 inclusive, copy the next byte -n+1 times.
        //     Else if n is 128, noop.
        // Endloop

        // The RLE-compressed data is preceded by a 2-byte data count for each row in the data,
        // which we're going to just skip.
        stbi__skip(s, h * channelCount * 2);

        // Read the RLE data by channel.
        for channel_index: 0..3 {
            channel: s32 = cast(s32) channel_index;
            p: *u8;

            p = out + channel;
            if channel >= channelCount {
                // Fill this channel with default data.
                fill: u8 = 0;
                if channel == 3 { fill = 255; }
                for 0..pixelCount-1 {
                    p.* = fill;
                    p += 4;
                }
            } else {
                // Read the RLE data.
                if stbi__psd_decode_rle(s, p, pixelCount) == 0 {
                    stbi__free(out);
                    return stbi__errpuc("corrupt", "bad RLE data");
                }
            }
        }

    } else {
        // We're at the raw image data.  It's each channel in order (Red, Green, Blue, Alpha, ...)
        // where each channel consists of an 8-bit (or 16-bit) value for each pixel in the image.

        // Read the data by channel.
        for channel_index: 0..3 {
            channel: s32 = cast(s32) channel_index;
            if channel >= channelCount {
                // Fill this channel with default data.
                if bitdepth == 16 && bpc == 16 {
                    q: *u16 = (cast(*u16) out) + channel;
                    val: u16 = 0;
                    if channel == 3 { val = 65535; }
                    for 0..pixelCount-1 {
                        q.* = val;
                        q += 4;
                    }
                } else {
                    p: *u8 = out + channel;
                    val: u8 = 0;
                    if channel == 3 { val = 255; }
                    for 0..pixelCount-1 {
                        p.* = val;
                        p += 4;
                    }
                }
            } else {
                if ri.bits_per_channel == 16 {    // output bpc
                    q: *u16 = (cast(*u16) out) + channel;
                    for 0..pixelCount-1 {
                        q.* = cast,trunc(u16) stbi__get16be(s);
                        q += 4;
                    }
                } else {
                    p: *u8 = out + channel;
                    if bitdepth == 16 {  // input bpc
                        for 0..pixelCount-1 {
                            p.* = cast,trunc(u8) (stbi__get16be(s) >> 8);
                            p += 4;
                        }
                    } else {
                        for 0..pixelCount-1 {
                            p.* = stbi__get8(s);
                            p += 4;
                        }
                    }
                }
            }
        }
    }

    // remove weird white matte from PSD
    if channelCount >= 4 {
        if ri.bits_per_channel == 16 {
            for i: 0..w*h-1 {
                pixel: *u16 = (cast(*u16) out) + 4 * i;
                if pixel[3] != 0 && pixel[3] != 65535 {
                    a: float = (cast(float) pixel[3]) / 65535.0;
                    ra: float = 1.0 / a;
                    inv_a: float = 65535.0 * (1.0 - ra);
                    // C: (stbi__uint16) (float); go through s64 so out-of-range values wrap instead of failing a cast check
                    pixel[0] = cast,trunc(u16) (cast(s64) ((cast(float) pixel[0]) * ra + inv_a));
                    pixel[1] = cast,trunc(u16) (cast(s64) ((cast(float) pixel[1]) * ra + inv_a));
                    pixel[2] = cast,trunc(u16) (cast(s64) ((cast(float) pixel[2]) * ra + inv_a));
                }
            }
        } else {
            for i: 0..w*h-1 {
                pixel: *u8 = out + 4 * i;
                if pixel[3] != 0 && pixel[3] != 255 {
                    a: float = (cast(float) pixel[3]) / 255.0;
                    ra: float = 1.0 / a;
                    inv_a: float = 255.0 * (1.0 - ra);
                    // C: (unsigned char) (float); go through s64 so out-of-range values wrap instead of failing a cast check
                    pixel[0] = cast,trunc(u8) (cast(s64) ((cast(float) pixel[0]) * ra + inv_a));
                    pixel[1] = cast,trunc(u8) (cast(s64) ((cast(float) pixel[1]) * ra + inv_a));
                    pixel[2] = cast,trunc(u8) (cast(s64) ((cast(float) pixel[2]) * ra + inv_a));
                }
            }
        }
    }

    // convert to desired output format
    if req_comp != 0 && req_comp != 4 {
        if ri.bits_per_channel == 16 {
            out = cast(*u8) stbi__convert_format16(cast(*u16) out, 4, req_comp, cast(u32) w, cast(u32) h);
        } else {
            out = stbi__convert_format(out, 4, req_comp, cast(u32) w, cast(u32) h);
        }
        if out == null return out; // stbi__convert_format frees input on failure
    }

    if comp != null { comp.* = 4; }
    y.* = h;
    x.* = w;

    return out;
}

stbi__psd_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    channelCount: s32 = 0;
    depth: s32 = 0;
    x: s32 = 0;
    y: s32 = 0;
    if stbi__get32be(s) != 0x38425053 {
        stbi__rewind(s);
        return 0;
    }
    if stbi__get16be(s) != 1 {
        stbi__rewind(s);
        return 0;
    }
    stbi__skip(s, 6);
    channelCount = stbi__get16be(s);
    if channelCount < 0 || channelCount > 16 {
        stbi__rewind(s);
        return 0;
    }
    y = cast,no_check(s32) stbi__get32be(s);
    x = cast,no_check(s32) stbi__get32be(s);
    depth = stbi__get16be(s);
    if depth != 8 && depth != 16 {
        stbi__rewind(s);
        return 0;
    }
    if stbi__get16be(s) != 3 {
        stbi__rewind(s);
        return 0;
    }
    res.type = STBI_type_psd;
    res.x = x;
    res.y = y;
    res.comp = 4;
    if depth == 16 {
        res.is_16_bit = 1;
    } else {
        res.is_16_bit = 0;
    }
    return 1;
}
// =================================================================================================
// stb_image.h v2.34 -> Jai port
// Part: GIF loader, Radiance RGBE HDR loader, PNM (PGM/PPM) loader
// (C source lines 6350-6876, 6877-7137, 7200-7393). Uses the Core API only (see CONVENTIONS.md).
// =================================================================================================

#scope_module

// *************************************************************************************************
// GIF loader -- public domain by Jean-Marc Lienher -- simplified/shrunk by stb

stbi__gif :: struct {
    w, h: s32;
    out: *u8;                    // output buffer (always 4 components)
    flags, bgindex, ratio, transparent, eflags: s32;
    color_table: *u8;
    parse, step: s32;
    lflags: s32;
    start_x, start_y: s32;
    max_x, max_y: s32;
    cur_x, cur_y: s32;
    line_size: s32;
    delay: s32;
    suffix: [4096 + 1] u8;       // one extra slot as sentinel
    prefix: [4096 + 1] u16;      // one extra slot as sentinel
    pal:  [256][3] u8;
    lpal: [256][3] u8;
}

stbi__gif_test_raw :: (s: *stbi__context) -> s32 {
    sz: s32;
    if stbi__get8(s) != #char "G" || stbi__get8(s) != #char "I" || stbi__get8(s) != #char "F" || stbi__get8(s) != #char "8" return 0;
    sz = stbi__get8(s);
    if sz != #char "9" && sz != #char "7" return 0;
    if stbi__get8(s) != #char "a" return 0;
    return 1;
}

stbi__gif_test :: (s: *stbi__context) -> s32 {
    r: s32 = stbi__gif_test_raw(s);
    stbi__rewind(s);
    return r;
}

// C: stbi_uc pal[256][3]  ->  pointer to rows. Row i is (pal + i).* (not pal[i]: subscripting a
// pointer to an array is changing meaning in Jai).
stbi__gif_parse_colortable :: (s: *stbi__context, pal: *[3] u8, num_entries: s32) {
    for i: 0..num_entries-1 {
        row := pal + i;
        row.*[0] = stbi__get8(s);
        row.*[1] = stbi__get8(s);
        row.*[2] = stbi__get8(s);
    }
}

stbi__gif_header :: (s: *stbi__context, g: *stbi__gif, comp: *s32, is_info: s32) -> s32 {
    version: u8;
    if stbi__get8(s) != #char "G" || stbi__get8(s) != #char "I" || stbi__get8(s) != #char "F" || stbi__get8(s) != #char "8" {
        return stbi__err("not GIF", "Corrupt GIF");
    }

    version = stbi__get8(s);
    if version != #char "7" && version != #char "9"  return stbi__err("not GIF", "Corrupt GIF");
    if stbi__get8(s) != #char "a"                    return stbi__err("not GIF", "Corrupt GIF");

    stbi__g_failure_reason = "";
    g.w = stbi__get16le(s);
    g.h = stbi__get16le(s);
    g.flags = stbi__get8(s);
    g.bgindex = stbi__get8(s);
    g.ratio = stbi__get8(s);
    g.transparent = -1;

    if g.w > cast(s32) STBI_MAX_DIMENSIONS || g.h > cast(s32) STBI_MAX_DIMENSIONS {
        return stbi__err("too large", "Very large image (corrupt?)");
    }
    if g.w == 0 || g.h == 0 {
        return stbi__err("zero pixels", "Zero-pixel image");
    }

    if comp != null {
        comp.* = 4;  // can't actually tell whether it's 3 or 4 until we parse the comments
    }

    if is_info != 0 return 1;

    if (g.flags & 0x80) != 0 {
        stbi__gif_parse_colortable(s, g.pal.data, cast(s32) (2 << (g.flags & 7)));
    } else {
        g.bgindex = -1; // no global color table -> bg color ignored
    }

    return 1;
}

stbi__gif_info_raw :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32) -> s32 {
    g := cast(*stbi__gif) stbi__malloc(size_of(stbi__gif));
    if g == null return stbi__err("outofmem", "Out of memory");
    if stbi__gif_header(s, g, comp, 1) == 0 {
        stbi__free(g);
        stbi__rewind(s);
        return 0;
    }
    if x != null { x.* = g.w; }
    if y != null { y.* = g.h; }
    stbi__free(g);
    return 1;
}

stbi__process_gif_raster :: (s: *stbi__context, g: *stbi__gif) -> *u8 {
    lzw_cs: u8;
    len, init_code: s32;
    first: u32;
    codesize, codemask, avail, oldcode, bits, valid_bits, clear, cur: s32;
    revbuf: [4096] u8 = ---;
    revind: s32;

    lzw_cs = stbi__get8(s);
    // GIF89a spec: cs should correspond to number of actual pixel values, but 1-bit
    // images need to signal 2. we don't support literals >8 bits, so legal range is
    // [2,8].
    if lzw_cs < 2 || lzw_cs > 8 return stbi__errpuc("bad code size", "Corrupt GIF");
    clear = (cast(s32) 1) << (cast(s32) lzw_cs);
    first = 1;
    codesize = (cast(s32) lzw_cs) + 1;
    codemask = ((cast(s32) 1) << codesize) - 1;
    bits = 0;
    valid_bits = 0;
    init_code = 0;
    while init_code < clear {
        g.prefix[init_code] = 0;
        g.suffix[init_code] = cast,trunc(u8) init_code;
        init_code += 1;
    }

    // support no starting clear code
    avail = clear + 2;
    oldcode = -1;

    len = 0;
    while true {
        code: s32;
        while valid_bits < codesize {
            if len == 0 {
                len = stbi__get8(s); // start new block
                if len == 0 return g.out;
            }
            len -= 1;
            bits |= (cast(s32) stbi__get8(s)) << valid_bits;
            valid_bits += 8;
        }

        code = bits & codemask;
        bits >>= codesize;
        valid_bits -= codesize;
        // @OPTIMIZE: is there some way we can accelerate the non-clear path?
        if code == clear {  // clear code
            codesize = (cast(s32) lzw_cs) + 1;
            codemask = ((cast(s32) 1) << codesize) - 1;
            avail = clear + 2;
            oldcode = -1;
            first = 0;
        } else if code == clear + 1 { // end of stream code
            stbi__skip(s, len);
            len = stbi__get8(s);
            while len > 0 {
                stbi__skip(s, len);
                len = stbi__get8(s);
            }
            return g.out;
        } else if code <= avail {
            if first != 0 {
                return stbi__errpuc("no clear code", "Corrupt GIF");
            }

            revind = 4096;
            cur = code;
            if code == avail { // self-reference case
                if oldcode < 0 {
                    return stbi__errpuc("illegal code in raster", "Corrupt GIF");
                }
                // chase oldcode to find its first character
                cur = oldcode;
                while cur >= clear {
                    cur = g.prefix[cur];
                }
                // add the first character at the end of revbuf; consumes 1 slot
                revind -= 1;
                revbuf[revind] = cast,trunc(u8) cur;
                cur = oldcode;
            }
            // walk linked list of prefixes to emit bytes in reverse order to revbuf
            // safe: longest chain possible can't contain more than 4096 - (clear + 2) <= 4094 bytes,
            // since every code below clear+2 terminates the chain and any code above has a
            // "prefix" link to a lower-numbered code
            while cur >= clear {
                revind -= 1;
                revbuf[revind] = g.suffix[cur];
                cur = g.prefix[cur];
            }

            // one final slot in revbuf: still guaranteed to be <=4096 bytes, so revind >= 0 at the end
            revind -= 1;
            revbuf[revind] = cast,trunc(u8) cur;
            if oldcode >= 0 {
                g.prefix[avail] = cast,trunc(u16) oldcode;
                g.suffix[avail] = cast,trunc(u8) cur;
                if avail < 4096 { // increment avail unless dict is already full
                    avail += 1;
                    if avail > codemask && avail < 4096 {
                        codesize += 1;
                        codemask = ((cast(s32) 1) << codesize) - 1;
                    }
                }
            }
            oldcode = code;

            // turn decoded bytes into pixels
            while revind < 4096 && g.cur_y < g.max_y {
                col: u8 = revbuf[revind];
                if (cast(s32) col) != g.transparent {
                    c := g.color_table + (cast(s32) col) * 3;
                    p := g.out + (g.cur_x + g.cur_y);
                    p[0] = c[0];
                    p[1] = c[1];
                    p[2] = c[2];
                    p[3] = 255;
                }
                g.cur_x += 4;

                if g.cur_x >= g.max_x {
                    g.cur_x = g.start_x;
                    g.cur_y += g.step;

                    while g.cur_y >= g.max_y && g.parse > 0 {
                        g.step = ((cast(s32) 1) << g.parse) * g.line_size;
                        g.cur_y = g.start_y + (g.step >> 1);
                        g.parse -= 1;
                    }
                }
                revind += 1;
            }
        } else {
            return stbi__errpuc("illegal code in raster", "Corrupt GIF");
        }
    }
    return null; // not reached
}

// this function is designed to support animated gifs, although stb_image doesn't support it
// two back is the image from two frames ago, used for a very specific disposal format
stbi__gif_load_next :: (s: *stbi__context, g: *stbi__gif, comp: *s32, req_comp: s32, saved: *u8) -> *u8 {
    dispose, first_frame: s32;
    x, y, w, h: s32;
    // STBI_NOTUSED(req_comp);

    // on first frame, any non-written pixels get the background colour (non-transparent)
    first_frame = 0;
    if g.out == null {
        if stbi__gif_header(s, g, comp, 0) == 0 return null; // stbi__g_failure_reason set by stbi__gif_header
        if !stbi__mad3sizes_valid(4, g.w, g.h, 0) {
            return stbi__errpuc("too large", "GIF image is too large");
        }
        g.out = cast(*u8) stbi__malloc(4 * g.w * g.h);
        if g.out == null {
            return stbi__errpuc("outofmem", "Out of memory");
        }

        first_frame = 1;
        memset(g.out, 0, 4 * g.w * g.h); // clear to transparent
    } else {
        // second frame - how do we dispose of the previous one?
        dispose = (g.eflags & 0x1C) >> 2;
        if dispose == 3 && saved == null {
            dispose = 2; // if I don't have an image to revert back to, default to the old background
        }

        if dispose == 3 { // use previous graphic
            y = g.start_y;
            while y < g.max_y {
                memcpy(g.out + (y + g.start_x), saved + (y + g.start_x), g.max_x - g.start_x);
                y += g.line_size;
            }
        } else if dispose == 2 { // use background color
            y = g.start_y;
            while y < g.max_y {
                bg: [4] u8; // = { 0, 0, 0, 0 }

                if g.bgindex >= 0 && g.transparent < 0 {
                    // memcpy(bg, g->pal[g->bgindex], 3);
                    bg[0] = g.pal[g.bgindex][0];
                    bg[1] = g.pal[g.bgindex][1];
                    bg[2] = g.pal[g.bgindex][2];
                    bg[3] = 255;
                }
                x = g.start_x;
                while x < g.max_x {
                    g.out[y + x] = bg[x & 3];
                    x += 1;
                }
                y += g.line_size;
            }
        } else {
            // This is a non-disposal case either way, just leave the pixels as they are.
        }
    }

    while true {
        tag: s32 = stbi__get8(s);
        if tag == 0x2C { /* Image Descriptor */
            x = stbi__get16le(s);
            y = stbi__get16le(s);
            w = stbi__get16le(s);
            h = stbi__get16le(s);
            if ((x + w) > g.w) || ((y + h) > g.h) {
                return stbi__errpuc("bad Image Descriptor", "Corrupt GIF");
            }

            g.line_size = g.w * 4;
            g.start_x = x * 4;
            g.start_y = y * g.line_size;
            g.max_x   = g.start_x + w * 4;
            g.max_y   = g.start_y + h * g.line_size;
            g.cur_x   = g.start_x;
            g.cur_y   = g.start_y;

            // if the width of the specified rectangle is 0, that means
            // we may not see *any* pixels or the image is malformed;
            // to make sure this is caught, move the current y down to
            // max_y (which is what out_gif_code checks).
            if w == 0 {
                g.cur_y = g.max_y;
            }

            g.lflags = stbi__get8(s);

            if (g.lflags & 0x40) != 0 {
                g.step = 8 * g.line_size; // first interlaced spacing
                g.parse = 3;
            } else {
                g.step = g.line_size;
                g.parse = 0;
            }

            if (g.lflags & 0x80) != 0 {
                stbi__gif_parse_colortable(s, g.lpal.data, cast(s32) (2 << (g.lflags & 7)));
                g.color_table = cast(*u8) g.lpal.data;
            } else if (g.flags & 0x80) != 0 {
                g.color_table = cast(*u8) g.pal.data;
            } else {
                return stbi__errpuc("missing color table", "Corrupt GIF");
            }

            // if we have a background color set and no transparent color, first frame should clear to background
            // first frame needs to initialize the image
            if first_frame != 0 && g.bgindex >= 0 && g.transparent < 0 {
                bg: [4] u8; // = { 0, 0, 0, 255 }
                bg[3] = 255;
                for i: 0..2 {
                    bg[i] = g.pal[g.bgindex][i];
                }
                for i: 0..g.h * g.line_size - 1 {
                    g.out[i] = bg[i & 3];
                }
            }

            return stbi__process_gif_raster(s, g);

        } else if tag == 0x21 { // Comment Extension.
            len: s32;
            ext: s32 = stbi__get8(s);
            if ext == 0xF9 { // Graphic Control Extension.
                len = stbi__get8(s);
                if len == 4 {
                    g.eflags = stbi__get8(s);
                    g.delay = 10 * stbi__get16le(s); // delay - 1/100th of a second, saving as 1/1000ths.

                    g.transparent = stbi__get8(s);
                    if (g.eflags & 0x01) == 0 {
                        g.transparent = -1;
                    }
                } else {
                    stbi__skip(s, len);
                    continue; // C: 'break' out of the switch -> next tag
                }
            }
            len = stbi__get8(s);
            while len != 0 {
                stbi__skip(s, len);
                len = stbi__get8(s);
            }

        } else if tag == 0x3B { // gif stream termination code
            return cast(*u8) s; // using '1' causes warning on some compilers

        } else {
            return stbi__errpuc("unknown code", "Corrupt GIF");
        }
    }
    return null; // not reached
}

stbi__gif_frame_hdr :: struct {
    prev: *stbi__gif_frame_hdr; // pointer to previous frame
    delay: s32;
    // pixel data follows after hdr in same allocation
}

stbi__load_gif_main :: (s: *stbi__context, delays: **s32, x: *s32, y: *s32, z: *s32, comp: *s32, req_comp: s32) -> *void {
    ok: s32 = 1;
    layers: s32 = 0;
    stride: s32 = 0;
    totalbytes: s32 = 0;
    i: s32;
    out: *u8 = null;
    saved_pixels: *u8 = null;
    frames: *stbi__gif_frame_hdr = null;
    frame: *stbi__gif_frame_hdr;
    g: *stbi__gif;

    // make sure we initialize everything that is passed in so we have defined values if we return
    x.* = 0;
    y.* = 0;
    z.* = 0;
    comp.* = 0;
    if delays != null {
        delays.* = null;
    }

    if stbi__gif_test(s) == 0 {
        return stbi__errpuc("not GIF", "Image is not a GIF.");
    }

    g = cast(*stbi__gif) stbi__malloc(size_of(stbi__gif));
    if g == null {
        return stbi__errpuc("outofmem", "Out of memory");
    }
    memset(g, 0, size_of(stbi__gif));

    while true {
        pixels: *u8 = stbi__gif_load_next(s, g, comp, req_comp, saved_pixels);
        if pixels == null {
            ok = 0;
            break;
        }
        if pixels == cast(*u8) s break; // end of animated gif marker

        x.* = g.w;
        y.* = g.h;
        stride = g.w * g.h * 4;

        // we ensure g.w > 0, g.h > 0; that means totalbytes > 0 and this check
        // also guarantees that layers doesn't overflow
        if !stbi__addints_valid(totalbytes, stride) {
            ok = stbi__err("toobig", "Too many bytes in decoded GIF");
            break;
        }
        totalbytes += stride;

        // allocate this frame
        frame = cast(*stbi__gif_frame_hdr) stbi__malloc_mad3(g.w, g.h, 4, cast(s32) size_of(stbi__gif_frame_hdr));
        if frame == null {
            ok = stbi__err("outofmem", "Out of memory");
            break;
        }

        frame.prev = frames;
        frame.delay = g.delay;
        memcpy(cast(*void) (frame + 1), pixels, stride); // pixels go right after frame data
        frames = frame;
        layers += 1;

        // if this frame is not in "restore to previous" disposal mode (which "un-paints" it),
        // it becomes the next reference frame
        if (g.eflags & 0x1c) != 0x0c {
            saved_pixels = cast(*u8) (frame + 1);
        }
    }

    // free temp decode buffer
    stbi__free(g.out);

    // allocate output space
    if ok != 0 {
        if delays != null {
            delays.* = cast(*s32) stbi__malloc_mad2(layers, cast(s32) size_of(s32), 0);
            if delays.* == null { ok = 0; }   // ok &= *delays != NULL;
        }

        if ok != 0 {
            out = cast(*u8) stbi__malloc_mad2(layers, stride, 0);
            if out == null { ok = 0; }        // ok &= out != NULL;
        }
    }

    // move all frames over, then free them
    i = layers - 1;
    while i >= 0 {
        if delays != null && delays.* != null {
            delay_array: *s32 = delays.*;
            delay_array[i] = frames.delay;
        }
        if out != null {
            memcpy(out + i * stride, cast(*void) (frames + 1), stride);
            if stbi__vertically_flip_on_load() {
                stbi__vertical_flip(out + i * stride, g.w, g.h, 4);
            }
        }

        frame = frames.prev;
        stbi__free(frames); // free current frame
        frames = frame;
        i -= 1;
    }

    // do the final conversion after loading everything
    if out != null && req_comp != 0 && req_comp != 4 {
        out = stbi__convert_format(out, 4, req_comp, cast(u32) g.w, cast(u32) (layers * g.h));
    }

    // if conversion failed, also free delays
    if out == null && delays != null && delays.* != null {
        stbi__free(delays.*);
        delays.* = null;
    }

    stbi__free(g);
    z.* = layers;
    return out;
}

stbi__gif_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    u: *u8 = null;
    g := cast(*stbi__gif) stbi__malloc(size_of(stbi__gif));
    if g == null {
        return stbi__errpuc("outofmem", "Out of memory");
    }

    memset(g, 0, size_of(stbi__gif));

    // STBI_NOTUSED(ri);

    u = stbi__gif_load_next(s, g, comp, req_comp, null);
    if u == cast(*u8) s { u = null; }  // end of animated gif marker
    if u != null {
        x.* = g.w;
        y.* = g.h;

        // moved conversion to after successful load so that the same
        // can be done for multiple frames.
        if req_comp != 0 && req_comp != 4 {
            u = stbi__convert_format(u, 4, req_comp, cast(u32) g.w, cast(u32) g.h);
        }
    } else if g.out != null {
        // if there was an error and we allocated an image buffer, free it!
        stbi__free(g.out);
    }
    stbi__free(g);

    return u;
}

stbi__gif_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    if stbi__gif_info_raw(s, *res.x, *res.y, *res.comp) != 0 {
        res.type = STBI_type_gif;
        return 1;
    }
    return 0;
}

// *************************************************************************************************
// Radiance RGBE HDR loader
// originally by Nicolas Schulz

stbi__hdr_test_core :: (s: *stbi__context, signature: string) -> s32 {
    for i: 0..signature.count-1 {
        if stbi__get8(s) != signature[i] return 0;
    }
    stbi__rewind(s);
    return 1;
}

stbi__hdr_test :: (s: *stbi__context) -> s32 {
    r: s32 = stbi__hdr_test_core(s, "#?RADIANCE\n");
    stbi__rewind(s);
    if r == 0 {
        r = stbi__hdr_test_core(s, "#?RGBE\n");
        stbi__rewind(s);
    }
    return r;
}

STBI__HDR_BUFLEN :: 1024;

stbi__hdr_gettoken :: (z: *stbi__context, buffer: *u8) -> *u8 {
    len: s32 = 0;
    c: u8 = 0;

    c = stbi__get8(z);

    while stbi__at_eof(z) == 0 && c != #char "\n" {
        buffer[len] = c;
        len += 1;
        if len == STBI__HDR_BUFLEN - 1 {
            // flush to end of line
            while stbi__at_eof(z) == 0 && stbi__get8(z) != #char "\n" {
            }
            break;
        }
        c = stbi__get8(z);
    }

    buffer[len] = 0;
    return buffer;
}

// C: strcmp(a, b) == 0, with a NUL-terminated and b a literal without NULs.
stbi__hdr_str_equal :: (a: *u8, b: string) -> bool {
    for i: 0..b.count-1 {
        if a[i] != b[i] return false; // also stops at a's NUL terminator
    }
    return a[b.count] == 0;
}

// C: strncmp(a, b, strlen(b)) == 0, with a NUL-terminated and b a literal without NULs.
stbi__hdr_str_has_prefix :: (a: *u8, b: string) -> bool {
    for i: 0..b.count-1 {
        if a[i] != b[i] return false; // also stops at a's NUL terminator
    }
    return true;
}

// C: (int) strtol(str, endptr, 10). Skips leading white space, optional sign, decimal digits.
// If no digits are found, *endptr = str and 0 is returned. Out-of-range values saturate to the
// s32 range (what strtol does with a 32-bit long).
stbi__hdr_strtol :: (str: *u8, endptr: **u8) -> s32 {
    p := str;
    // isspace: ' ', '\t', '\n', '\v', '\f', '\r'
    while p.* == #char " " || p.* == #char "\t" || p.* == #char "\n" || p.* == 0x0B || p.* == 0x0C || p.* == #char "\r" {
        p += 1;
    }
    negative := false;
    if p.* == #char "-" {
        negative = true;
        p += 1;
    } else if p.* == #char "+" {
        p += 1;
    }
    if p.* < #char "0" || p.* > #char "9" {
        // no conversion performed
        if endptr != null { endptr.* = str; }
        return 0;
    }
    value: s64 = 0;
    while p.* >= #char "0" && p.* <= #char "9" {
        if value <= 2147483648 { // stop accumulating once out of s32 range (avoids s64 overflow)
            value = value * 10 + cast(s64) (p.* - #char "0");
        }
        p += 1;
    }
    if negative { value = -value; }
    if value > 2147483647  { value = 2147483647; }
    if value < -2147483648 { value = -2147483648; }
    if endptr != null { endptr.* = p; }
    return cast(s32) value;
}

// C: float explut[256]  ->  *float
stbi__hdr_makelut :: (explut: *float, req_comp: s32) {
    explut[0] = 0.0; // exponent 0 always gives 0.0f
    for k: 1..255 {
        explut[k] = cast(float) stbi__ldexp(1.0, (cast(s32) k) - (128 + 8));
        // when req_comp <= 2, we convert to grayscale instead by averaging the three channels;
        // fold the /3 into the scale factor
        if req_comp <= 2 {
            explut[k] /= 3.0;
        }
    }
}

stbi__hdr_convert :: (output: *float, input: *u8, req_comp: s32, explut: *float) {
    scale: float = explut[cast(s32) input[3]];
    if req_comp <= 2 {
        output[0] = (cast(float) ((cast(s32) input[0]) + (cast(s32) input[1]) + (cast(s32) input[2])) + 1.5) * scale;
        if req_comp == 2 { output[1] = 1.0; }
    } else {
        output[0] = (cast(float) input[0] + 0.5) * scale;
        output[1] = (cast(float) input[1] + 0.5) * scale;
        output[2] = (cast(float) input[2] + 0.5) * scale;
        if req_comp == 4 { output[3] = 1.0; }
    }
}

stbi__hdr_load_pixels :: (s: *stbi__context, hdr_data: *float, width: s32, height: s32, req_comp: s32, isrle_in: s32, scanline: *u8) -> s32 {
    isrle := isrle_in;
    x, y, k: s32;
    rgbe: [4] u8;
    count, value: u8;
    explut: [256] float = ---;

    stbi__hdr_makelut(explut.data, req_comp);

    // image data is stored as some number of scanlines
    y = 0;
    while y < height {
        rgbe[0] = stbi__get8(s);
        rgbe[1] = stbi__get8(s);
        rgbe[2] = stbi__get8(s);
        rgbe[3] = stbi__get8(s);
        if isrle == 0 || rgbe[0] != 2 || rgbe[1] != 2 || (rgbe[2] & 0x80) != 0 {
            // data is not RLE, this was the first pixel
            isrle = 0;
            x = 0;
            while true {
                stbi__hdr_convert(hdr_data + (y * width + x) * req_comp, rgbe.data, req_comp, explut.data);
                x += 1;
                if x >= width break;
                rgbe[0] = stbi__get8(s);
                rgbe[1] = stbi__get8(s);
                rgbe[2] = stbi__get8(s);
                rgbe[3] = stbi__get8(s);
            }
            y += 1;   // (C: ++y of the for loop)
            continue;
        }
        if (((cast(s32) rgbe[2]) << 8) | (cast(s32) rgbe[3])) != width return stbi__err("invalid decoded scanline length", "corrupt HDR");

        k = 0;
        while k < 4 {
            x = 0;
            while x < width {
                count = stbi__get8(s);
                if count > 128 {
                    // Run
                    value = stbi__get8(s);
                    count -= 128;
                    if count == 0 || width - x < cast(s32) count return stbi__err("corrupt", "bad RLE data in HDR");
                    while count > 0 {   // while (count--)
                        count -= 1;
                        scanline[x * 4 + k] = value;
                        x += 1;
                    }
                } else {
                    // Dump
                    if count == 0 || width - x < cast(s32) count return stbi__err("corrupt", "bad RLE data in HDR");
                    while count > 0 {   // while (count--)
                        count -= 1;
                        scanline[x * 4 + k] = stbi__get8(s);
                        x += 1;
                    }
                }
            }
            k += 1;
        }
        x = 0;
        while x < width {
            stbi__hdr_convert(hdr_data + (y * width + x) * req_comp, scanline + x * 4, req_comp, explut.data);
            x += 1;
        }
        y += 1;
    }

    return 1;
}

stbi__hdr_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp_in: s32, ri: *stbi__result_info) -> *float {
    req_comp := req_comp_in;
    buffer: [STBI__HDR_BUFLEN] u8 = ---;
    token: *u8;
    valid: s32 = 0;
    width, height: s32;
    scanline: *u8 = null;
    hdr_data: *float;
    isrle: s32;
    headerToken: *u8;
    // STBI_NOTUSED(ri);

    if req_comp < 0 || req_comp > 4 {
        return stbi__errpf("bad req_comp", "Invalid number of required components");
    }

    // Check identifier
    headerToken = stbi__hdr_gettoken(s, buffer.data);
    if !stbi__hdr_str_equal(headerToken, "#?RADIANCE") && !stbi__hdr_str_equal(headerToken, "#?RGBE") {
        return stbi__errpf("not HDR", "Corrupt HDR image");
    }

    // Parse header
    while true {
        token = stbi__hdr_gettoken(s, buffer.data);
        if token[0] == 0 break;
        if stbi__hdr_str_equal(token, "FORMAT=32-bit_rle_rgbe") { valid = 1; }
    }

    if valid == 0  return stbi__errpf("unsupported format", "Unsupported HDR format");

    // Parse width and height
    // can't use sscanf() if we're not using stdio!
    token = stbi__hdr_gettoken(s, buffer.data);
    if !stbi__hdr_str_has_prefix(token, "-Y ")  return stbi__errpf("unsupported data layout", "Unsupported HDR format");
    token += 3;
    height = stbi__hdr_strtol(token, *token);
    while token.* == #char " " { token += 1; }
    if !stbi__hdr_str_has_prefix(token, "+X ")  return stbi__errpf("unsupported data layout", "Unsupported HDR format");
    token += 3;
    width = stbi__hdr_strtol(token, null);

    if width <= 0 || width > cast(s32) STBI_MAX_DIMENSIONS || height <= 0 || height > cast(s32) STBI_MAX_DIMENSIONS {
        return stbi__errpf("invalid size", "Invalid image size (corrupt?)");
    }

    x.* = width;
    y.* = height;

    if comp != null { comp.* = 3; }
    if req_comp == 0 { req_comp = 3; }

    if !stbi__mad4sizes_valid(width, height, req_comp, cast(s32) size_of(float), 0) {
        return stbi__errpf("too large", "HDR image is too large");
    }

    // Read data
    hdr_data = cast(*float) stbi__malloc_mad4(width, height, req_comp, cast(s32) size_of(float), 0);
    if hdr_data == null {
        return stbi__errpf("outofmem", "Out of memory");
    }

    // for sizes where it's legal, assume RLE unless proven otherwise
    if width >= 8 && width < 32768 {
        isrle = 1;
    } else {
        isrle = 0;
    }
    if isrle != 0 {
        scanline = cast(*u8) stbi__malloc_mad2(width, 4, 0);
        if scanline == null {
            stbi__free(hdr_data);
            return stbi__errpf("outofmem", "Out of memory");
        }
    }

    if stbi__hdr_load_pixels(s, hdr_data, width, height, req_comp, isrle, scanline) == 0 {
        stbi__free(hdr_data);
        hdr_data = null;
    }

    if scanline != null {
        stbi__free(scanline);
    }

    return hdr_data;
}

stbi__hdr_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    buffer: [STBI__HDR_BUFLEN] u8 = ---;
    token: *u8;
    valid: s32 = 0;
    x, y: s32;

    if stbi__hdr_test(s) == 0 {
        stbi__rewind(s);
        return 0;
    }

    while true {
        token = stbi__hdr_gettoken(s, buffer.data);
        if token[0] == 0 break;
        if stbi__hdr_str_equal(token, "FORMAT=32-bit_rle_rgbe") { valid = 1; }
    }

    if valid == 0 {
        stbi__rewind(s);
        return 0;
    }
    token = stbi__hdr_gettoken(s, buffer.data);
    if !stbi__hdr_str_has_prefix(token, "-Y ") {
        stbi__rewind(s);
        return 0;
    }
    token += 3;
    y = stbi__hdr_strtol(token, *token);
    while token.* == #char " " { token += 1; }
    if !stbi__hdr_str_has_prefix(token, "+X ") {
        stbi__rewind(s);
        return 0;
    }
    token += 3;
    x = stbi__hdr_strtol(token, null);

    res.type = STBI_type_hdr;
    res.x = x;
    res.y = y;
    res.comp = 3;
    res.is_hdr = 1;
    return 1;
}

// *************************************************************************************************
// Portable Gray Map and Portable Pixel Map loader
// by Ken Miller
//
// PGM: http://netpbm.sourceforge.net/doc/pgm.html
// PPM: http://netpbm.sourceforge.net/doc/ppm.html

stbi__pnm_test :: (s: *stbi__context) -> s32 {
    p, t: u8;
    p = stbi__get8(s);
    t = stbi__get8(s);
    if p != #char "P" || (t != #char "2" && t != #char "3" && t != #char "5" && t != #char "6") {
        stbi__rewind(s);
        return 0;
    }
    return 1;
}

stbi__pnm_isspace :: (c: u8) -> s32 {
    // ' ', '\t', '\n', '\v', '\f', '\r'
    if c == #char " " || c == #char "\t" || c == #char "\n" || c == 0x0B || c == 0x0C || c == #char "\r" return 1;
    return 0;
}

stbi__pnm_skip_whitespace :: (s: *stbi__context, c: *u8) {
    while true {
        while stbi__at_eof(s) == 0 && stbi__pnm_isspace(c.*) != 0 {
            c.* = stbi__get8(s);
        }

        if stbi__at_eof(s) != 0 || c.* != #char "#" break;

        while stbi__at_eof(s) == 0 && c.* != #char "\n" && c.* != #char "\r" {
            c.* = stbi__get8(s);
        }
    }
}

stbi__pnm_getinteger :: (s: *stbi__context, c: *u8) -> s32 {
    value: s32 = 0;

    while stbi__at_eof(s) == 0 && c.* >= #char "0" && c.* <= #char "9" {
        value = value * 10 + cast(s32) (c.* - #char "0");
        c.* = stbi__get8(s);
        if (value > 214748364) || (value == 214748364 && c.* > #char "7") {
            return stbi__err("integer parse overflow", "Parsing an integer in the PPM overflowed a 32-bit int");
        }
    }

    return value;
}

stbi__pnm_info_internal :: (s: *stbi__context, x_in: *s32, y_in: *s32, comp_in: *s32, maxv: *s32, isascii_in: *s32) -> s32 {
    dummy: s32;
    c, p, t: u8;
    x := x_in;
    y := y_in;
    comp := comp_in;
    isascii := isascii_in;

    if x == null       { x = *dummy; }
    if y == null       { y = *dummy; }
    if comp == null    { comp = *dummy; }
    if isascii == null { isascii = *dummy; }

    stbi__rewind(s);
    isascii.* = 0;

    // Get identifier
    p = stbi__get8(s);
    t = stbi__get8(s);
    if p != #char "P" || (t != #char "2" && t != #char "3" && t != #char "5" && t != #char "6") {
        stbi__rewind(s);
        return 0;
    }

    // '2'/'5' is 1-component .pgm; '3'/'6' is 3-component .ppm
    if t == #char "3" || t == #char "6" {
        comp.* = 3;
    } else {
        comp.* = 1;
    }
    if t == #char "2" || t == #char "3" {
        isascii.* = 1;
    } else {
        isascii.* = 0;
    }

    c = stbi__get8(s);
    stbi__pnm_skip_whitespace(s, *c);

    x.* = stbi__pnm_getinteger(s, *c); // read width
    if x.* == 0 {
        return stbi__err("invalid width", "PPM image header had zero or overflowing width");
    }
    stbi__pnm_skip_whitespace(s, *c);

    y.* = stbi__pnm_getinteger(s, *c); // read height
    if y.* == 0 {
        return stbi__err("invalid width", "PPM image header had zero or overflowing width");
    }
    stbi__pnm_skip_whitespace(s, *c);

    maxv.* = stbi__pnm_getinteger(s, *c);  // read max value
    if maxv.* == 0 {
        return stbi__err("invalid maxv", "PPM image header had zero maxv");
    } else if maxv.* > 65535 {
        return stbi__err("max value > 65535", "PPM image supports only 8-bit and 16-bit images");
    } else if maxv.* > 255 {
        return 16;
    } else {
        return 8;
    }
}

stbi__pnm_load :: (s: *stbi__context, x: *s32, y: *s32, comp: *s32, req_comp: s32, ri: *stbi__result_info) -> *void {
    out: *u8;
    maxv, expected_maxv, nvals, isascii: s32;
    bpv: s32; // bytes per value

    ri.bits_per_channel = stbi__pnm_info_internal(s, cast(*s32) (*s.img_x), cast(*s32) (*s.img_y), *s.img_n, *maxv, *isascii);
    if ri.bits_per_channel == 0 {
        return null;
    }

    if s.img_y > cast(u32) STBI_MAX_DIMENSIONS return stbi__errpuc("too large", "Very large image (corrupt?)");
    if s.img_x > cast(u32) STBI_MAX_DIMENSIONS return stbi__errpuc("too large", "Very large image (corrupt?)");

    x.* = cast(s32) s.img_x;
    y.* = cast(s32) s.img_y;
    if comp != null { comp.* = s.img_n; }

    bpv = ri.bits_per_channel / 8;

    if !stbi__mad4sizes_valid(s.img_n, cast(s32) s.img_x, cast(s32) s.img_y, bpv, 0) {
        return stbi__errpuc("too large", "PNM too large");
    }

    out = cast(*u8) stbi__malloc_mad4(s.img_n, cast(s32) s.img_x, cast(s32) s.img_y, bpv, 0);
    if out == null return stbi__errpuc("outofmem", "Out of memory");
    nvals = s.img_n * (cast(s32) s.img_x) * (cast(s32) s.img_y);
    if isascii == 0 {
        if stbi__getn(s, out, nvals * bpv) == 0 {
            stbi__free(out);
            return stbi__errpuc("bad PNM", "PNM file truncated");
        }
    } else {
        c: u8 = stbi__get8(s);
        for i: 0..nvals-1 {
            val: s32;
            stbi__pnm_skip_whitespace(s, *c);
            val = stbi__pnm_getinteger(s, *c);
            if val < 0 {
                stbi__free(out);
                return null; // error already set
            }
            if val > maxv { val = maxv - 1; }
            if bpv == 1 {
                out[i] = cast,trunc(u8) val;
            } else {
                out[i*2 + 0] = cast,trunc(u8) (val >> 8); // BE to match binary reader, fixed up below
                out[i*2 + 1] = cast,trunc(u8) val;
            }
        }
    }

    // expected_maxv conversion
    if bpv == 1 {
        expected_maxv = 255;
    } else {
        expected_maxv = 65535;
    }
    if bpv == 2 {
        out16 := cast(*u16) out;
        for i: 0..nvals-1 {
            val: u32 = ((cast(u32) out[i*2 + 0]) << 8) + (cast(u32) out[i*2 + 1]); // BE
            if maxv != expected_maxv {
                if val >= cast(u32) maxv { val = cast(u32) (maxv - 1); }
                val = (val * cast(u32) expected_maxv) / cast(u32) maxv;
            }
            out16[i] = cast,trunc(u16) val;
        }
    } else if maxv != expected_maxv {
        for i: 0..nvals-1 {
            val: s32 = out[i];
            if val >= maxv { val = maxv - 1; }
            out[i] = cast,trunc(u8) ((val * expected_maxv) / maxv);
        }
    }

    if req_comp != 0 && req_comp != s.img_n {
        if bpv == 2 {
            out = cast(*u8) stbi__convert_format16(cast(*u16) out, s.img_n, req_comp, s.img_x, s.img_y);
        } else {
            out = stbi__convert_format(out, s.img_n, req_comp, s.img_x, s.img_y);
        }
    }
    return out;
}

stbi__pnm_info :: (s: *stbi__context, res: *stbi_info_res) -> s32 {
    maxv: s32;
    bits: s32 = stbi__pnm_info_internal(s, *res.x, *res.y, *res.comp, *maxv, null);
    if bits != 0 {
        res.type = STBI_type_pnm;
        if bits == 16 {
            res.is_16_bit = 1;
        } else {
            res.is_16_bit = 0;
        }
        return 1;
    } else {
        return 0;
    }
}

/*
------------------------------------------------------------------------------
This software is available under 2 licenses -- choose whichever you prefer.
------------------------------------------------------------------------------
ALTERNATIVE A - MIT License
Copyright (c) 2017 Sean Barrett
Permission is hereby granted, free of charge, to any person obtaining a copy of
this software and associated documentation files (the "Software"), to deal in
the Software without restriction, including without limitation the rights to
use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
of the Software, and to permit persons to whom the Software is furnished to do
so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
------------------------------------------------------------------------------
ALTERNATIVE B - Public Domain (www.unlicense.org)
This is free and unencumbered software released into the public domain.
Anyone is free to copy, modify, publish, use, compile, sell, or distribute this
software, either in source code form or as a compiled binary, for any purpose,
commercial or non-commercial, and by any means.
In jurisdictions that recognize copyright laws, the author or authors of this
software dedicate any and all copyright interest in the software to the public
domain. We make this dedication for the benefit of the public at large and to
the detriment of our heirs and successors. We intend this dedication to be an
overt act of relinquishment in perpetuity of all present and future rights to
this software under copyright law.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN
ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
------------------------------------------------------------------------------
*/
