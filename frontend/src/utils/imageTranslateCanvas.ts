import type { DetectedBox } from "../types/ocr";

interface SampledColors {
  bgFill: string;
  textColor: string;
  strokeColor: string;
  isDark: boolean;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.max(lo, Math.min(hi, v));
}

function median(values: number[]): number {
  if (values.length === 0) return 255;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 1
    ? sorted[mid]
    : Math.round((sorted[mid - 1] + sorted[mid]) / 2);
}

/**
 * Lấy mẫu màu nền quanh viền ngoài (2-4px) của bounding box để tô che chữ gốc tiệp màu tự nhiên.
 */
function sampleBoxColors(
  imgData: ImageData,
  x1: number,
  y1: number,
  x2: number,
  y2: number
): SampledColors {
  const { width, height, data } = imgData;
  const rs: number[] = [];
  const gs: number[] = [];
  const bs: number[] = [];

  const pushPixel = (px: number, py: number) => {
    const cx = clamp(Math.round(px), 0, width - 1);
    const cy = clamp(Math.round(py), 0, height - 1);
    const idx = (cy * width + cx) * 4;
    rs.push(data[idx]);
    gs.push(data[idx + 1]);
    bs.push(data[idx + 2]);
  };

  const stepX = Math.max(1, Math.floor((x2 - x1) / 14));
  const stepY = Math.max(1, Math.floor((y2 - y1) / 8));

  for (let x = x1; x <= x2; x += stepX) {
    pushPixel(x, y1 - 2);
    pushPixel(x, y2 + 2);
  }
  for (let y = y1; y <= y2; y += stepY) {
    pushPixel(x1 - 2, y);
    pushPixel(x2 + 2, y);
  }

  const r = median(rs);
  const g = median(gs);
  const b = median(bs);
  const luminance = 0.299 * r + 0.587 * g + 0.114 * b;
  const isDark = luminance < 135;

  return {
    bgFill: `rgba(${r}, ${g}, ${b}, 0.94)`,
    textColor: isDark ? "#ffffff" : "#111827",
    strokeColor: isDark ? "rgba(0, 0, 0, 0.55)" : "rgba(255, 255, 255, 0.45)",
    isDark,
  };
}

function wrapLines(
  ctx: CanvasRenderingContext2D,
  text: string,
  maxWidth: number
): string[] {
  const clean = text.replace(/\s+/g, " ").trim();
  if (!clean) return [];

  const words = clean.split(" ");
  const lines: string[] = [];
  let current = "";

  const pushWrappedToken = (token: string) => {
    let chunk = "";
    for (const ch of token) {
      const test = chunk + ch;
      if (chunk && ctx.measureText(test).width > maxWidth) {
        lines.push(chunk);
        chunk = ch;
      } else {
        chunk = test;
      }
    }
    if (chunk) current = chunk;
  };

  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (ctx.measureText(candidate).width <= maxWidth) {
      current = candidate;
    } else if (!current) {
      pushWrappedToken(word);
    } else {
      lines.push(current);
      current = "";
      if (ctx.measureText(word).width <= maxWidth) {
        current = word;
      } else {
        pushWrappedToken(word);
      }
    }
  }
  if (current) lines.push(current);
  return lines;
}

function fitTextInBox(
  ctx: CanvasRenderingContext2D,
  text: string,
  boxW: number,
  boxH: number,
  fontFamily: string
): { fontSize: number; lines: string[]; lineHeight: number } {
  const padX = Math.max(4, Math.min(10, boxW * 0.06));
  const padY = Math.max(2, Math.min(8, boxH * 0.08));
  const availW = Math.max(16, boxW - padX * 2);
  const availH = Math.max(12, boxH - padY * 2);

  const maxFont = clamp(Math.floor(Math.min(boxH * 0.78, 42)), 11, 42);
  const minFont = 9;

  for (let size = maxFont; size >= minFont; size -= 1) {
    ctx.font = `600 ${size}px ${fontFamily}`;
    const lines = wrapLines(ctx, text, availW);
    const lineHeight = Math.ceil(size * 1.18);
    if (lines.length * lineHeight <= availH) {
      return { fontSize: size, lines, lineHeight };
    }
  }

  ctx.font = `600 ${minFont}px ${fontFamily}`;
  const lines = wrapLines(ctx, text, availW);
  const lineHeight = Math.ceil(minFont * 1.15);
  const maxVisibleLines = Math.max(1, Math.floor(availH / lineHeight));
  return {
    fontSize: minFont,
    lines: lines.slice(0, maxVisibleLines),
    lineHeight,
  };
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number
) {
  const radius = Math.min(r, w / 2, h / 2);
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.lineTo(x + w - radius, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
  ctx.lineTo(x + w, y + h - radius);
  ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
  ctx.lineTo(x + radius, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
  ctx.lineTo(x, y + radius);
  ctx.quadraticCurveTo(x, y, x + radius, y);
  ctx.closePath();
}

export function renderTranslatedImageToDataUrl(
  imageDataUrl: string,
  boxes: DetectedBox[],
  translations: Record<string, string>
): Promise<string> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onerror = () => reject(new Error("Không tải được ảnh gốc để vẽ bản dịch."));
    img.onload = () => {
      const w = img.naturalWidth;
      const h = img.naturalHeight;
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        reject(new Error("Không khởi tạo được canvas vẽ ảnh dịch."));
        return;
      }

      ctx.drawImage(img, 0, 0, w, h);
      const imgData = ctx.getImageData(0, 0, w, h);
      const fontFamily =
        '"Segoe UI", "Inter", "Noto Sans", system-ui, -apple-system, sans-serif';

      for (const box of boxes) {
        const translated = (translations[box.id] ?? "").trim();
        if (!translated) continue;

        const pad = 2;
        const x1 = clamp(Math.floor(box.x1) - pad, 0, w - 1);
        const y1 = clamp(Math.floor(box.y1) - pad, 0, h - 1);
        const x2 = clamp(Math.ceil(box.x2) + pad, x1 + 4, w);
        const y2 = clamp(Math.ceil(box.y2) + pad, y1 + 4, h);
        const bw = x2 - x1;
        const bh = y2 - y1;

        const colors = sampleBoxColors(imgData, x1, y1, x2, y2);

        // 1. Che nền chữ gốc tiệp màu ảnh
        ctx.save();
        drawRoundedRect(ctx, x1, y1, bw, bh, Math.min(6, Math.min(bw, bh) * 0.18));
        ctx.fillStyle = colors.bgFill;
        ctx.fill();
        ctx.clip();

        // 2. Tính cỡ chữ & xuống dòng vừa khít trong khung
        const { fontSize, lines, lineHeight } = fitTextInBox(
          ctx,
          translated,
          bw,
          bh,
          fontFamily
        );

        ctx.font = `600 ${fontSize}px ${fontFamily}`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = colors.textColor;

        const totalTextH = lines.length * lineHeight;
        const startY = y1 + (bh - totalTextH) / 2 + lineHeight / 2;
        const centerX = x1 + bw / 2;

        for (let i = 0; i < lines.length; i++) {
          const ly = startY + i * lineHeight;
          if (colors.isDark) {
            ctx.lineWidth = Math.max(1.5, fontSize * 0.12);
            ctx.strokeStyle = colors.strokeColor;
            ctx.lineJoin = "round";
            ctx.strokeText(lines[i], centerX, ly);
          }
          ctx.fillText(lines[i], centerX, ly);
        }
        ctx.restore();
      }

      resolve(canvas.toDataURL("image/png"));
    };
    img.src = imageDataUrl;
  });
}
