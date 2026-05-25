from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


OUT_DIR = Path("figures")
OUT_DIR.mkdir(exist_ok=True)


DATA = [
    ("Pyraformer", "Time-series", 21.01),
    ("NHITS", "Time-series", 16.07),
    ("Autoformer", "Time-series", 15.39),
    ("NBEATS", "Time-series", 15.25),
    ("Informer", "Time-series", 12.13),
    ("DLinear", "Time-series", 11.75),
    ("TimeMixer", "Time-series", 10.98),
    ("ETSformer", "Time-series", 10.58),
    ("TSMixer", "Time-series", 8.07),
    ("TimeXer", "Time-series", 5.04),
    ("FEDformer", "Time-series", 3.16),
    ("Crossformer", "Time-series", 3.00),
    ("iTransformer", "Time-series", 1.41),
    ("PatchTST", "Time-series", -7.81),
    ("ConvLSTM", "Spatiotemporal", 26.47),
    ("PredRNNv2", "Spatiotemporal", 16.06),
    ("MAU", "Spatiotemporal", 11.80),
    ("PredRNNPP", "Spatiotemporal", 9.20),
    ("Earthformer", "Spatiotemporal", 2.38),
    ("SimVP", "Spatiotemporal", 2.19),
]


def font(size, bold=False):
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\calibrib.ttf" if bold else r"C:\Windows\Fonts\calibri.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def draw_badge(draw, xy, text, fill, outline, text_fill, fnt):
    x, y = xy
    pad_x, pad_y = 18, 10
    bbox = draw.textbbox((0, 0), text, font=fnt)
    w = bbox[2] - bbox[0] + pad_x * 2
    h = bbox[3] - bbox[1] + pad_y * 2
    draw.rounded_rectangle((x, y, x + w, y + h), radius=14, fill=fill, outline=outline, width=2)
    draw.text((x + pad_x, y + pad_y - 1), text, font=fnt, fill=text_fill)
    return x + w


def render_png():
    width, height = 2400, 1500
    bg = "#ffffff"
    ink = "#263238"
    muted = "#667085"
    axis = "#9aa4b2"
    grid = "#e7eaee"
    orange = "#c85a32"
    orange_light = "#f0b49b"
    blue_gray = "#6b7f99"
    mars_pale = "#fff1e8"

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    f_title = font(44, True)
    f_sub = font(25)
    f_axis = font(23)
    f_label = font(24)
    f_group = font(22, True)
    f_value = font(22, True)
    f_badge = font(23, True)

    left = 390
    right = 2220
    top = 220
    row_h = 48
    group_gap = 40
    chart_left = 830
    chart_right = 2060
    zero = chart_left + (0 - (-10)) / 40 * (chart_right - chart_left)

    draw.text((120, 74), "Cross-Architecture Controlled Comparison", font=f_title, fill=ink)
    draw.text(
        (122, 132),
        "Relative RMSE improvement after adding PhaseWarp to each forecasting backbone",
        font=f_sub,
        fill=muted,
    )

    end1 = draw_badge(draw, (1690, 70), "19 / 20 improved", mars_pale, "#e9b69f", orange, f_badge)
    draw_badge(draw, (end1 + 16, 70), "1 boundary case", "#eef3f8", "#b8c4d2", blue_gray, f_badge)

    xmin, xmax = -10, 30
    ticks = [-10, 0, 10, 20, 30]
    for tick in ticks:
        x = chart_left + (tick - xmin) / (xmax - xmin) * (chart_right - chart_left)
        draw.line((x, top - 25, x, height - 205), fill=grid, width=2)
        label = f"{tick}%"
        bbox = draw.textbbox((0, 0), label, font=f_axis)
        draw.text((x - (bbox[2] - bbox[0]) / 2, height - 168), label, font=f_axis, fill=muted)
    draw.line((zero, top - 35, zero, height - 195), fill=axis, width=3)
    draw.text((chart_left, height - 120), "Relative RMSE improvement (%)", font=f_axis, fill=muted)

    y = top
    grouped = [
        ("Time-series models", [item for item in DATA if item[1] == "Time-series"]),
        ("Spatiotemporal models", [item for item in DATA if item[1] == "Spatiotemporal"]),
    ]
    for group_name, rows in grouped:
        draw.text((120, y + 4), group_name.upper(), font=f_group, fill=orange if "Spatiotemporal" in group_name else blue_gray)
        draw.line((120, y + 35, chart_right, y + 35), fill="#edf0f3", width=2)
        y += 55

        for name, _, value in rows:
            bar_y = y + 10
            name_bbox = draw.textbbox((0, 0), name, font=f_label)
            draw.text((left - (name_bbox[2] - name_bbox[0]), y + 1), name, font=f_label, fill=ink)

            x_value = chart_left + (value - xmin) / (xmax - xmin) * (chart_right - chart_left)
            color = orange if value >= 5 else (orange_light if value >= 0 else blue_gray)
            if value >= 0:
                draw.rounded_rectangle((zero, bar_y, x_value, bar_y + 21), radius=8, fill=color)
                dot_x = x_value
                value_x = x_value + 14
            else:
                draw.rounded_rectangle((x_value, bar_y, zero, bar_y + 21), radius=8, fill=color)
                dot_x = x_value
                value_x = x_value - 86
            draw.ellipse((dot_x - 6, bar_y - 2, dot_x + 6, bar_y + 23), fill=color)

            value_text = f"{value:+.2f}%"
            draw.text((value_x, y - 1), value_text, font=f_value, fill=color)
            y += row_h
        y += group_gap

    draw.text((120, height - 48), "Data source: manuscript Table 4a-4b; bar length equals reported RMSE improvement rate.", font=f_sub, fill=muted)

    png_path = OUT_DIR / "phasewarp_cross_architecture_result_summary.png"
    img.save(png_path, dpi=(300, 300))
    return png_path


def render_svg():
    width, height = 2400, 1500
    chart_left, chart_right = 830, 2060
    top, row_h, group_gap = 220, 48, 40
    xmin, xmax = -10, 30
    zero = chart_left + (0 - xmin) / (xmax - xmin) * (chart_right - chart_left)

    def sx(v):
        return chart_left + (v - xmin) / (xmax - xmin) * (chart_right - chart_left)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="120" y="112" font-family="Arial, Helvetica, sans-serif" font-size="44" font-weight="700" fill="#263238">Cross-Architecture Controlled Comparison</text>',
        '<text x="122" y="164" font-family="Arial, Helvetica, sans-serif" font-size="25" fill="#667085">Relative RMSE improvement after adding PhaseWarp to each forecasting backbone</text>',
        '<rect x="1690" y="70" width="250" height="50" rx="14" fill="#fff1e8" stroke="#e9b69f" stroke-width="2"/>',
        '<text x="1710" y="104" font-family="Arial, Helvetica, sans-serif" font-size="23" font-weight="700" fill="#c85a32">19 / 20 improved</text>',
        '<rect x="1956" y="70" width="230" height="50" rx="14" fill="#eef3f8" stroke="#b8c4d2" stroke-width="2"/>',
        '<text x="1976" y="104" font-family="Arial, Helvetica, sans-serif" font-size="23" font-weight="700" fill="#6b7f99">1 boundary case</text>',
    ]

    for tick in [-10, 0, 10, 20, 30]:
        x = sx(tick)
        svg.append(f'<line x1="{x:.1f}" y1="{top - 25}" x2="{x:.1f}" y2="{height - 205}" stroke="#e7eaee" stroke-width="2"/>')
        svg.append(f'<text x="{x:.1f}" y="{height - 168}" text-anchor="middle" font-family="Arial, Helvetica, sans-serif" font-size="23" fill="#667085">{tick}%</text>')
    svg.append(f'<line x1="{zero:.1f}" y1="{top - 35}" x2="{zero:.1f}" y2="{height - 195}" stroke="#9aa4b2" stroke-width="3"/>')
    svg.append(f'<text x="{chart_left}" y="{height - 120}" font-family="Arial, Helvetica, sans-serif" font-size="23" fill="#667085">Relative RMSE improvement (%)</text>')

    y = top
    for group_name, rows in [
        ("Time-series models", [item for item in DATA if item[1] == "Time-series"]),
        ("Spatiotemporal models", [item for item in DATA if item[1] == "Spatiotemporal"]),
    ]:
        group_color = "#c85a32" if "Spatiotemporal" in group_name else "#6b7f99"
        svg.append(f'<text x="120" y="{y + 25}" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="700" fill="{group_color}">{group_name.upper()}</text>')
        svg.append(f'<line x1="120" y1="{y + 35}" x2="{chart_right}" y2="{y + 35}" stroke="#edf0f3" stroke-width="2"/>')
        y += 55
        for name, _, value in rows:
            bar_y = y + 10
            x_value = sx(value)
            color = "#c85a32" if value >= 5 else ("#f0b49b" if value >= 0 else "#6b7f99")
            svg.append(f'<text x="390" y="{y + 22}" text-anchor="end" font-family="Arial, Helvetica, sans-serif" font-size="24" fill="#263238">{name}</text>')
            if value >= 0:
                x = zero
                w = max(x_value - zero, 1)
                value_x = x_value + 14
                anchor = "start"
            else:
                x = x_value
                w = max(zero - x_value, 1)
                value_x = x_value - 14
                anchor = "end"
            svg.append(f'<rect x="{x:.1f}" y="{bar_y}" width="{w:.1f}" height="21" rx="8" fill="{color}"/>')
            svg.append(f'<circle cx="{x_value:.1f}" cy="{bar_y + 10.5}" r="8" fill="{color}"/>')
            svg.append(f'<text x="{value_x:.1f}" y="{y + 21}" text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" font-size="22" font-weight="700" fill="{color}">{value:+.2f}%</text>')
            y += row_h
        y += group_gap

    svg.append('<text x="120" y="1452" font-family="Arial, Helvetica, sans-serif" font-size="25" fill="#667085">Data source: manuscript Table 4a-4b; bar length equals reported RMSE improvement rate.</text>')
    svg.append("</svg>")

    svg_path = OUT_DIR / "phasewarp_cross_architecture_result_summary.svg"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    return svg_path


if __name__ == "__main__":
    print(render_png())
    print(render_svg())
