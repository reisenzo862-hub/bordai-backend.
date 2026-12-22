return {
    "labels": labels,
    "palette_rgb": palette_rgb,
    "foreground_mask": foreground_mask,
    "background_mask": background_mask,
    "pixel_width": int(pixel_width),
    "pixel_height": int(pixel_height),

    # Tamanho total da área escolhida
    "width_mm": float(width_mm),
    "height_mm": float(height_mm),

    # Tamanho real do desenho
    "content_width_mm": float(actual_width),
    "content_height_mm": float(actual_height),

    # Centralização
    "offset_x_mm": float(offset_x_mm),
    "offset_y_mm": float(offset_y_mm),
}
