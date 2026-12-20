/** Preserve key variant details; older snapshots can still be distinguished by SKU. */
export function productVariant(attributes: unknown, sku: string): string {
  if (attributes && typeof attributes === 'object' && !Array.isArray(attributes)) {
    const fields = attributes as Record<string, unknown>;
    const keys = ['颜色', 'color', 'Color', '尺寸', 'size', 'Size', '容量', 'capacity', 'Capacity', '配列', 'layout', 'Layout', '规格', 'variant'];
    const details = keys.flatMap(key => {
      const value = fields[key];
      return typeof value === 'string' && value.trim() && value.length <= 100 ? [value] : [];
    });
    if (details.length) return Array.from(new Set(details)).slice(0, 3).join(' / ');
  }
  return sku;
}
