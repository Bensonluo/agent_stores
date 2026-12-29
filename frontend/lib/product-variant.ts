/** A display glossary, never used to match requirements or change provider facts. */
const attributeLabels = new Map(Object.entries({
  颜色: 'Color', 色彩: 'Color mode', 尺寸: 'Size', 尺码: 'Size', 容量: 'Capacity',
  配列: 'Layout', 规格: 'Variant', 材质: 'Material', 类型: 'Type', 重量: 'Weight',
  长度: 'Length', 包装: 'Packaging', 品牌: 'Brand', 型号: 'Model', 数量: 'Quantity',
  连接: 'Connectivity', 接口: 'Port', 分辨率: 'Resolution', 刷新率: 'Refresh rate',
  面板: 'Panel', 续航: 'Battery life', 降噪: 'Noise cancellation', 供电: 'Power',
  功率: 'Power', 传感器: 'Sensor', 背光: 'Backlight', 轴体: 'Switch', 防水: 'Water resistance',
}));
const attributeValues = new Map(Object.entries({
  黑色: 'Black', 白色: 'White', 红色: 'Red', 蓝色: 'Blue', 绿色: 'Green',
  银色: 'Silver', 灰色: 'Gray', 金色: 'Gold', 粉色: 'Pink', 紫色: 'Purple',
  无线: 'Wireless', 有线: 'Wired', 蓝牙: 'Bluetooth', '2.4G无线': '2.4G wireless',
  主动降噪: 'Active noise cancellation', 被动降噪: 'Passive noise cancellation',
  支持: 'Supported', 不支持: 'Not supported', 是: 'Yes', 否: 'No', 无: 'None',
}));

export function attributeLabel(key: string, isEn: boolean) {
  return isEn ? attributeLabels.get(key) ?? key : key;
}

export function attributeValue(value: string, isEn: boolean) {
  if (!isEn) return value;
  return attributeValues.get(value) ?? value.replace(/^(\d+(?:\.\d+)?)英寸$/, '$1 in')
    .replace(/^(\d+)键$/, '$1 keys').replace(/^(\d+(?:\.\d+)?)小时$/, '$1 h');
}

const identityFields = new Set(['商户', '店铺', '品牌', '系列', '型号', 'brand', 'series', 'model']);
const compactFields = new Set(['颜色', 'color', '尺寸', '尺码', 'size', '容量', 'capacity', '配列', 'layout', '规格', 'variant']);

/** The catalog emits the variant axis before model details, after brand and series.
 * Keep it even for new categories, and include other short fields for older snapshots. */
export function productVariant(attributes: unknown, sku: string, isEn = false): string {
  if (!attributes || typeof attributes !== 'object' || Array.isArray(attributes)) return sku;
  const primary: string[] = [];
  const secondary: string[] = [];
  for (const [rawKey, rawValue] of Object.entries(attributes).slice(0, 17)) {
    const key = rawKey.trim();
    const field = key.toLowerCase();
    if (!key || key.length > 64 || identityFields.has(field) || typeof rawValue !== 'string') continue;
    const value = rawValue.trim();
    if (!value || value.length > 100) continue;
    const text = attributeValue(value, isEn);
    if (compactFields.has(field)) primary.push(text);
    else {
      const label = attributeLabel(key, isEn) + (isEn ? ': ' : '：') + text;
      (primary.length ? secondary : primary).push(label);
    }
  }
  const details: string[] = [];
  for (const label of new Set([...primary, ...secondary])) {
    if (details.length && [...details, label].join(' / ').length > 48) continue;
    details.push(label);
    if (details.length === 3) break;
  }
  return details.join(' / ') || sku;
}

/** Keep opaque store keys for grouping only, as in the assistant's summary. */
export function sellerLabel(attrs: Record<string, string> | undefined, sku: string) {
  const id = attrs?.['商户'];
  if (!id) return /^SKU-\d{8}$/.test(sku) ? 'demo-store' : '';
  if (typeof id !== 'string') return '';
  const name = typeof attrs?.['店铺'] === 'string' ? attrs['店铺'].trim() : '';
  const label = name !== id && /^[^<>\p{Cc}]{1,80}$/u.test(name) ? name : '';
  if (!/^[a-z][a-z0-9-]{1,22}[a-z0-9]$/.test(id) || /[0-9a-f]{16,}/.test(id)) return label;
  return label ? label + ' · ' + id : id;
}

type SellerLine = { sku_id: string; attributes?: Record<string, string>; subtotal_minor: number };

export function sellerSubtotals(lines: readonly SellerLine[]) {
  const sellers = new Map<string, { label: string; amount: number }>();
  for (const line of lines) {
    const seller = sellerLabel(line.attributes, line.sku_id);
    // Avoid a partial breakdown that cannot reconcile to the displayed total.
    if (!seller) return new Map<string, { label: string; amount: number }>();
    const id = line.attributes?.['商户'] || seller;
    const previous = sellers.get(id);
    sellers.set(id, {
      label: seller !== id ? seller : previous?.label ?? seller,
      amount: (previous?.amount ?? 0) + line.subtotal_minor,
    });
  }
  return sellers;
}
