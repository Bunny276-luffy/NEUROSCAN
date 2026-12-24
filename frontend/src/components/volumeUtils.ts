export interface VoxelSpacing {
  x_mm: number;
  y_mm: number;
  z_mm: number;
  voxel_volume_mm3: number;
  source: string;
}

export interface TumorPinpoint {
  has_tumor: boolean;
  centroid: {
    x: number;
    y: number;
    z: number;
    x_norm: number;
    y_norm: number;
    z_norm: number;
  };
  affected_slice_range: [number, number];
  affected_slice_range_1based: [number, number];
  affected_slice_count: number;
  peak_slice_index: number;
  peak_slice_1based: number;
  volume_cm3: {
    core: number;
    mean: number;
    outer_safety: number;
    total_core_all: number;
    total_mean_all: number;
    total_outer_all: number;
  };
  voxel_counts: {
    primary_core: number;
    primary_mean: number;
    primary_outer: number;
    total_core: number;
    total_mean: number;
    total_outer: number;
  };
  secondary_components: number;
  anatomical_region: string;
  orientation_note: string;
  bbox_3d: {
    x_min: number;
    x_max: number;
    y_min: number;
    y_max: number;
    z_min: number;
    z_max: number;
  };
  voxel_spacing: VoxelSpacing;
}

export interface SliceStat {
  z: number;
  filename: string;
  has_tumor: boolean;
  max_prob: number;
  area_core_px: number;
  area_mean_px: number;
  area_outer_px: number;
  margin_band_px: number;
  epistemic: number;
  aleatoric: number;
  estimated_fnr: number;
}

export interface VolumePayload {
  shape: [number, number, number]; // [Z, H, W]
  original_shape: [number, number, number];
  encoding: string;
  layout: string;
  mask_legend: Record<string, string>;
  intensity_gz_b64: string;
  mask_gz_b64: string;
  intensity_compressed_bytes: number;
  mask_compressed_bytes: number;
}

export interface StackInfo {
  num_slices: number;
  sort_source: string;
  skipped_masks: string[];
  skipped_masks_count: number;
  skipped_other_count: number;
  first_slice: string;
  last_slice: string;
  voxel_spacing: VoxelSpacing;
}

export interface DecodedPoint3D {
  x: number; // normalized physical space [-1, 1] roughly
  y: number;
  z: number;
  val: number; // brain intensity 0..1 OR mask zone 1/2/3
}

export interface DecodedVolume {
  Z: number;
  H: number;
  W: number;
  origZ: number;
  origH: number;
  origW: number;
  gray: Uint8Array;
  mask: Uint8Array;
  brainPoints: DecodedPoint3D[];
  tumorPoints: DecodedPoint3D[]; // val = 1 (outer), 2 (mean), 3 (core)
  physScale: [number, number, number]; // [sx, sy, sz] scaled so max extent = 2.0
}

function base64ToBytes(b64: string): Uint8Array {
  const binary = atob(b64);
  const len = binary.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function gunzipBytes(compressed: Uint8Array): Promise<Uint8Array> {
  if (typeof DecompressionStream === 'undefined') {
    throw new Error('Browser does not support DecompressionStream("gzip").');
  }
  const ds = new DecompressionStream('gzip');
  const writer = ds.writable.getWriter();
  const ab = compressed.buffer.slice(
    compressed.byteOffset,
    compressed.byteOffset + compressed.byteLength
  ) as ArrayBuffer;
  void writer.write(new Uint8Array(ab));
  void writer.close();

  const reader = ds.readable.getReader();
  const chunks: Uint8Array[] = [];
  let total = 0;
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    if (value) {
      chunks.push(value);
      total += value.byteLength;
    }
  }
  const out = new Uint8Array(total);
  let offset = 0;
  for (const c of chunks) {
    out.set(c, offset);
    offset += c.byteLength;
  }
  return out;
}

export function computePhysicalScale(
  Z: number,
  H: number,
  W: number,
  spacing: VoxelSpacing
): [number, number, number] {
  const extX = Math.max(1, W * spacing.x_mm);
  const extY = Math.max(1, H * spacing.y_mm);
  const extZ = Math.max(1, Z * spacing.z_mm);
  const maxExt = Math.max(extX, extY, extZ);
  // Return half-extents so the volume fits snugly inside [-1, 1]
  return [extX / maxExt, extY / maxExt, extZ / maxExt];
}

function build3DPointClouds(
  gray: Uint8Array,
  mask: Uint8Array,
  Z: number,
  H: number,
  W: number,
  physScale: [number, number, number]
): { brainPoints: DecodedPoint3D[]; tumorPoints: DecodedPoint3D[] } {
  const [hx, hy, hz] = physScale;
  const toNorm = (x: number, y: number, z: number): [number, number, number] => [
    ((x / Math.max(W - 1, 1)) * 2 - 1) * hx,
    ((y / Math.max(H - 1, 1)) * 2 - 1) * hy,
    ((z / Math.max(Z - 1, 1)) * 2 - 1) * hz,
  ];

  // Sample crisp brain silhouette surface voxels (capped ~2800 pts for smooth 60fps orbit)
  const brainPoints: DecodedPoint3D[] = [];
  const xyStep = W >= 192 ? 6 : 4;
  const zStep = Z > 64 ? 2 : 1;
  const thresh = 28;

  for (let z = 0; z < Z; z += zStep) {
    const zOff = z * H * W;
    for (let y = 0; y < H; y += xyStep) {
      const yOff = zOff + y * W;
      for (let x = 0; x < W; x += xyStep) {
        const v = gray[yOff + x];
        if (v < thresh) continue;
        // Keep mostly outer cortical shell so the inner 3D tumor shines through clearly
        const left = x >= xyStep ? gray[yOff + x - xyStep] : 0;
        const right = x + xyStep < W ? gray[yOff + x + xyStep] : 0;
        const up = y >= xyStep ? gray[zOff + (y - xyStep) * W + x] : 0;
        const down = y + xyStep < H ? gray[zOff + (y + xyStep) * W + x] : 0;
        const isEdge = left < thresh || right < thresh || up < thresh || down < thresh;
        if (!isEdge && z !== 0 && z < Z - zStep && (x % (xyStep * 3) !== 0 || y % (xyStep * 3) !== 0)) {
          continue;
        }
        const [nx, ny, nz] = toNorm(x, y, z);
        brainPoints.push({ x: nx, y: ny, z: nz, val: isEdge ? Math.min(1, v / 220) : (v / 255) * 0.45 });
      }
    }
  }

  // Extract 3-zone CRC tumor surface voxels (preserve all core detail, keep crisp surface)
  const tumorPoints: DecodedPoint3D[] = [];
  const tStep = W >= 192 ? 3 : 2;
  for (let z = 0; z < Z; z++) {
    const zOff = z * H * W;
    for (let y = 0; y < H; y += tStep) {
      const yOff = zOff + y * W;
      for (let x = 0; x < W; x += tStep) {
        const mv = mask[yOff + x];
        if (mv === 0) continue;
        // Skip empty-air corner background specks only in 3D point cloud display
        if (mv === 1 && gray[yOff + x] < 10) continue;
        // Surface check inside same zone or superior/inferior slice
        const sameL = x >= tStep && mask[yOff + x - tStep] >= mv;
        const sameR = x + tStep < W && mask[yOff + x + tStep] >= mv;
        const sameU = y >= tStep && mask[zOff + (y - tStep) * W + x] >= mv;
        const sameD = y + tStep < H && mask[zOff + (y + tStep) * W + x] >= mv;
        const sameP = z > 0 && mask[(z - 1) * H * W + y * W + x] >= mv;
        const sameN = z + 1 < Z && mask[(z + 1) * H * W + y * W + x] >= mv;
        if (sameL && sameR && sameU && sameD && sameP && sameN) continue;
        const [nx, ny, nz] = toNorm(x, y, z);
        tumorPoints.push({ x: nx, y: ny, z: nz, val: mv });
      }
    }
  }

  // Cap extreme point counts cleanly without losing lesion density
  const maxTumorPts = 5500;
  let finalTumor = tumorPoints;
  if (tumorPoints.length > maxTumorPts) {
    const stride = Math.ceil(tumorPoints.length / maxTumorPts);
    finalTumor = tumorPoints.filter((p, i) => p.val === 3 ? i % Math.max(1, stride - 1) === 0 : i % stride === 0);
  }

  const maxBrainPts = 3200;
  let finalBrain = brainPoints;
  if (brainPoints.length > maxBrainPts) {
    const stride = Math.ceil(brainPoints.length / maxBrainPts);
    finalBrain = brainPoints.filter((_, i) => i % stride === 0);
  }

  return { brainPoints: finalBrain, tumorPoints: finalTumor };
}

export async function decodeVolumePayload(
  payload: VolumePayload,
  spacing: VoxelSpacing
): Promise<DecodedVolume> {
  const [Z, H, W] = payload.shape;
  const [origZ, origH, origW] = payload.original_shape;

  const [gray, mask] = await Promise.all([
    gunzipBytes(base64ToBytes(payload.intensity_gz_b64)),
    gunzipBytes(base64ToBytes(payload.mask_gz_b64)),
  ]);

  const physScale = computePhysicalScale(Z, H, W, spacing);
  const { brainPoints, tumorPoints } = build3DPointClouds(gray, mask, Z, H, W, physScale);

  return {
    Z,
    H,
    W,
    origZ,
    origH,
    origW,
    gray,
    mask,
    brainPoints,
    tumorPoints,
    physScale,
  };
}
