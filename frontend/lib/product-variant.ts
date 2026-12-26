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

/** Preserve key variant details; older snapshots can still be distinguished by SKU. */
export function productVariant(attributes: unknown, sku: string, isEn = false): string {
  if (attributes && typeof attributes === 'object' && !Array.isArray(attributes)) {
    const fields = attributes as Record<string, unknown>;
    const keys = ['颜色', 'color', 'Color', '尺寸', '尺码', 'size', 'Size', '容量', 'capacity', 'Capacity', '配列', 'layout', 'Layout', '规格', 'variant'];
    const details = keys.flatMap(key => {
      const value = fields[key];
      return typeof value === 'string' && value.trim() && value.length <= 100 ? [attributeValue(value, isEn)] : [];
    });
    if (details.length) return Array.from(new Set(details)).slice(0, 3).join(' / ');
  }
  return sku;
}
