/** Plain names for the model inputs and categories, in both languages. */
export const FIELD: Record<string, [string, string]> = {
  amount: ["Amount", "Nominal"],
  hour: ["Hour of day", "Jam"],
  amount_vs_usual: ["Times the usual amount", "Kali nominal biasa"],
  distance_km: ["Distance from home (km)", "Jarak dari rumah (km)"],
  new_device: ["New device", "Perangkat baru"],
  new_merchant: ["First time at merchant", "Merchant baru"],
  abroad: ["Outside Indonesia", "Luar negeri"],
  online: ["Online", "Online"],
  count_1h: ["Payments in last hour", "Transaksi 1 jam terakhir"],
  count_24h: ["Payments in last 24 h", "Transaksi 24 jam terakhir"],
  minutes_since_last: ["Minutes since previous", "Menit sejak sebelumnya"],
  category: ["Category", "Kategori"],
};
export const CATEGORY: Record<string, [string, string]> = {
  groceries: ["Groceries", "Belanja harian"], dining: ["Dining", "Makan"], transport: ["Transport", "Transportasi"],
  bills: ["Bills", "Tagihan"], fashion: ["Fashion", "Fesyen"], electronics: ["Electronics", "Elektronik"],
  travel: ["Travel", "Perjalanan"], gaming: ["Gaming", "Game"], crypto: ["Crypto", "Kripto"],
};
export const YES_NO = ["new_device", "new_merchant", "abroad", "online"];
export const STATUS: Record<string, [string, string]> = {
  open: ["Waiting", "Menunggu"], blocked: ["Blocked", "Diblokir"],
  approved: ["Released", "Diloloskan"], auto: ["Passed", "Lolos otomatis"],
};
