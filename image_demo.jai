// Small test for stb_image_jai: prints the image info and an ASCII preview.
//
//   jai image_demo.jai -import_dir modules
//   image_demo <image file>

#import "Basic";
#import "stb_image_jai";

main :: () {
    args := get_command_line_arguments();
    if args.count < 2 {
        print("usage: image_demo <image file>\n");
        return;
    }
    path := args[1];

    info := stbi_info2(path);
    if info.type == STBI_type_unsupported {
        print("stbi_info2 failed: %\n", stbi_failure_reason());
        return;
    }
    print("type % - % x % - % channels - 16 bit: % - hdr: %\n", info.type, info.x, info.y, info.comp, info.is_16_bit, info.is_hdr);

    w, h, n: s32;
    data := stbi_load(path, *w, *h, *n, 4);
    if data == null {
        print("stbi_load failed: %\n", stbi_failure_reason());
        return;
    }
    defer stbi_image_free(data);

    // ASCII preview, at most 64 columns wide (terminal cells are about 2x taller than wide)
    ramp := " .:-=+*#%@";
    cols: s64 = 64;
    if cast(s64) w < cols { cols = cast(s64) w; }
    rows: s64 = (cast(s64) h * cols) / (cast(s64) w * 2);
    if rows < 1 { rows = 1; }

    builder: String_Builder;
    ry: s64 = 0;
    while ry < rows {
        rx: s64 = 0;
        while rx < cols {
            px: s64 = (rx * cast(s64) w) / cols;
            py: s64 = (ry * cast(s64) h) / rows;
            p := data + (py * cast(s64) w + px) * 4;
            lum: s64 = (cast(s64) p[0] * 77 + cast(s64) p[1] * 150 + cast(s64) p[2] * 29) >> 8;
            lum = (lum * cast(s64) p[3]) / 255;
            idx: s64 = (lum * (ramp.count - 1)) / 255;
            append(*builder, ramp[idx]);
            rx += 1;
        }
        append(*builder, "\n");
        ry += 1;
    }
    print("%", builder_to_string(*builder));
}
