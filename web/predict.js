// FairList in-browser predictor: walks the exported XGBoost trees.
function encodeHome(M, h) {
  const f = {
    SQUARE_FEET: h.sqft, NO_BEDROOMS: h.beds, FULL_BATHS: h.full, HALF_BATHS: h.half,
    HOME_AGE: 2025 - h.year, PARKING: h.parking, LAUNDRY_IN_UNIT: h.laundry,
    MONTHS_SINCE_2024: h.month ?? 24,
  };
  M.cities.forEach(c => f["CITY_" + c] = h.city === c ? 1 : 0);
  M.types.forEach(t => f["TYPE_" + t] = h.type === t ? 1 : 0);
  M.zips.forEach(z => f["ZIP_" + z] = h.zip === z ? 1 : 0);
  f.ZIP_other = M.zips.includes(h.zip) ? 0 : 1;
  return f;
}
function walk(node, f) {
  while (Array.isArray(node)) {
    const v = f[node[0]];
    node = (v === undefined || v === null || Number.isNaN(v)) ? (node[4] ? node[2] : node[3])
         : (v < node[1] ? node[2] : node[3]);
  }
  return node;
}
function predictPrice(M, h) {
  const f = encodeHome(M, h);
  let s = M.base;
  for (const t of M.trees) s += walk(t, f);
  return Math.exp(s);
}
if (typeof module !== "undefined") module.exports = { predictPrice, encodeHome };
