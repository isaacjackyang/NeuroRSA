"""NeuroRSA 軟體架構圖（PIL 手繪、可重繪）。

改內容只動 DATA BLOCK，之後 `python render_architecture.py architecture.png` 重跑。
地雷規避（沿用 cjk-table-image 的規矩）：逐字字型 fallback、token 感知斷行、
兩輪計算高度、長邊 <2048 px、先做缺字檢查再畫。
"""
from __future__ import annotations

import os
import sys

from PIL import Image, ImageDraw, ImageFont

FONT_CHAIN = [p for p in ("C:/Windows/Fonts/msjh.ttc", "C:/Windows/Fonts/mingliu.ttc")
              if os.path.exists(p)]
if not FONT_CHAIN:
    raise SystemExit("找不到 CJK 字型")

W = 1440
PAD_X = 30
CARD_GAP = 14
BAND_GAP = 40

SIZES = {"title": 40, "sub": 21, "band": 25, "card": 23, "body": 19, "foot": 18, "note": 17}
LINE_H = {"title": 50, "sub": 30, "band": 32, "card": 29, "body": 25, "foot": 25, "note": 23}

INK = (21, 38, 53)
MUTED = (84, 103, 122)
BORDER = (208, 218, 227)
BG = (244, 246, 248)
ACCENT = (14, 116, 109)
ACCENT_SOFT = (232, 244, 242)
AMBER = (255, 246, 224)
BAND_FILL = (255, 255, 255)
CARD_FILL = (247, 249, 251)
KEY = (255, 243, 214)

# ============ DATA BLOCK ============
TITLE = "NeuroRSA 軟體架構"
SUBTITLE = ("模型核心 → 訓練與課程 → 自適應研究 → 無人值守外殼\n"
            "層與層之間只用檔案當介面（無 DB、無 queue）；行數為 2026-12-11 實測")

BANDS = [
    ("① 模型與資料核心（neurorsa/）", [
        ("model.py 366 行", "模型本體：Standard 與 Looped Transformer、MLP Mixer、ModelConfig"),
        ("arithmetic.py 377 行", "四則運算資料族 add／sub／mul／div"),
        ("domain・encoding・quantization", "質數與因數域、二進位編碼、QAT 精度表"),
        ("artifact.py 343 行", ".nrsa 套件：format 2、SHA-256、shape 驗證"),
        ("data・dataset_store", "載入與封存，含跨 split 重疊檢查"),
    ], 3),
    ("② 訓練與課程", [
        ("training.py 770 行", "單容量訓練：多卡與 CPU 混合、OOM 接手、Checkpoint、控制檔"),
        ("curriculum.py 733 行", "七級正式課程：一模型一 optimizer，提交前不落盤權重"),
        ("model_growth.py 509 行", "成長與剪枝算子：Net2Net 複製、寬度／FFN／attention 變形"),
        ("runtime.py 225 行", "決定性演算、執行緒、裝置解析（CUDA 雙序號地雷在這層）"),
        ("benchmark.py 184 行", "完全正確率、Wilson CI、逐任務分解"),
        ("diagnostics.py 353 行", "ANLS 診斷：梯度分層、單批擬合探測、遺忘率"),
    ], 3),
    ("③ 自適應研究：三層要分清楚", [
        ("train --sampling adaptive", "訓練內自適應取樣：退步任務提高比例，進 Checkpoint"),
        ("adaptive.py 1,005 行（V0.1）", "控制器閉環 plan→diagnose→decide→advance；不落盤權重，不會變強"),
        ("adaptive_v1.py 1,490 行（V1.0）", "分支→開發集評選 incumbent→退步回滾→每輪存檔→--resume；rounds=null 即無限輪"),
        ("tools/autoresearch.py＋core 14 模組", "調參環：提案→600 秒 trial→primary 評分→閘門 A/B→升格（帳本 19 欄）"),
        ("tools/diagnostic_kb.py（新）", "175 條規則：現象→待檢驗假設→診斷實驗→處置，含 P0 到 P6 優先序"),
    ], 2),
    ("④ 無人值守外殼（Hermes cron＋排程腳本）", [
        ("發車器 launch", "每 2 小時（調參）與每 2 小時 45 分（進化）；閘門全過才脱離啟動訓練"),
        ("看門狗 watch", "算事件層指紋：升格／回滾／崩潰／卡住才推播，並附 KB 規則行"),
        ("GPU 租約 gpu.lease.json", "兩條自轉輪流用同一張空卡（torch cuda:1）；程序死＝租約 free"),
        ("控制檔 pause／stop", "runs/autoresearch/run.control；evolve-v1/adaptive-v1.control"),
        ("Studio 與推論（8088／server.py）", "工作檯、Agent API、訓練監控、匯出與推論"),
    ], 2),
]

FILES_BOX = ("⑤ 檔案介面＝層與層之間唯一的橋", [
    "訓練 run：metrics.json、validation.json、final-evaluation.json、studio.json、checkpoint.pt、.nrsa",
    "演化 run：registry.json（incumbent、rounds、best_dev 逐難度 list）、live-round.json、report.json、checkpoints/",
    "調參帳本：results.tsv（primary、gate_delta、decision）、best_trial.json、pending_promotions.json、history.jsonl",
    "外殼狀態：runs/autoloop/gpu.lease.json、autoloop_state.json、autoloop.log、evolve.log",
])

REDLINES = ("紅線（架構的一部份，不是建議）", [
    "program.md 不得改；dataset_v3/manifest.json 與 gate_pool_v1 不動",
    "evaluation/blind_eval_v1 永不進訓練：封存測驗集不可被自動搜尋反覆利用",
    "model.py 編碼層不動；七級契約 tests/test_curriculum.py 為契約",
    "KB 的 cause 只能當假設；不得只以 Loss 停滯判定容量不足",
    "測試基準 376 passed 5 skipped：只准增加測試，不准減少、不准改成 skip",
])

FOOT = ("來源：README.md 的實測行數與本輪實跑產物；本檔由 docs/architecture/render_architecture.py 產生，改內容重跑即出新圖"
        "｜缺口：KB 只給建議不跑實驗、ATS 四項護欄零件尚未接線、租約只在發車時仲裁")
# ============ /DATA BLOCK ============


def fonts():
    out = []
    for path in FONT_CHAIN:
        cache = {}
        for name, size in SIZES.items():
            cache[name] = ImageFont.truetype(path, size, index=0)
        out.append((path, cache))
    return out


CHAIN = fonts()


def has_glyph(font, ch):
    if ch == " ":
        return True
    box = font.getbbox(ch)
    return bool(box) and box[2] > 1


def pick_font(ch, kind):
    for _, cache in CHAIN:
        if has_glyph(cache[kind], ch):
            return cache[kind]
    return None


def runs_of(text, kind):
    """依字型分段：同一字型的連續字合成一個 run（逐字 fallback）。"""
    runs = []
    for ch in text:
        font = pick_font(ch, kind) or pick_font("？", kind)
        if runs and runs[-1][0] is font:
            runs[-1][1] += ch
        else:
            runs.append([font, ch])
    return runs


def text_width(text, kind):
    return sum(font.getlength(part) for font, part in runs_of(text, kind))


def tokens(text):
    """token 感知：ASCII／數字／連字號一段算一個 token，CJK 逐字。"""
    out, buf = [], ""
    for ch in text:
        if ch.isascii() and not ch.isspace():
            buf += ch
        else:
            if buf:
                out.append(buf)
                buf = ""
            out.append(ch)
    if buf:
        out.append(buf)
    return out


def wrap(text, kind, max_w):
    lines = []
    for para in text.split("\n"):
        line = ""
        for tok in tokens(para):
            trial = line + tok
            if not line or text_width(trial, kind) <= max_w:
                line = trial
            else:
                lines.append(line)
                line = tok
        lines.append(line)
    return [ln for ln in lines if ln.strip() != ""]


def draw_mixed(draw, x, y, text, kind, fill):
    for font, part in runs_of(text, kind):
        draw.text((x, y), part, font=font, fill=fill)
        x += font.getlength(part)
    return x


def check_glyphs():
    kinds = list(SIZES)
    text = TITLE + SUBTITLE + FOOT
    for title, cards, _ in BANDS:
        text += title + "".join(t + b for t, b in cards)
    text += FILES_BOX[0] + "".join(FILES_BOX[1]) + REDLINES[0] + "".join(REDLINES[1])
    missing = sorted({ch for ch in set(text) if ch.strip() and pick_font(ch, "body") is None})
    report = []
    for ch in missing:
        report.append((ch, [k for k in kinds if pick_font(ch, k) is None]))
    return report


def layout():
    """第一輪：算出每個 band／box 的真實高度與所有斷行結果。"""
    inner_w = W - 2 * PAD_X
    model = []
    y = 26
    header_h = LINE_H["title"] + 8
    for sub_line in wrap(SUBTITLE, "sub", inner_w):
        header_h += LINE_H["sub"]
    y += header_h + 18

    for band_title, cards, cols in BANDS:
        card_w = (inner_w - (cols - 1) * CARD_GAP) / cols
        rows = [cards[i:i + cols] for i in range(0, len(cards), cols)]
        row_heights = []
        wrapped = []
        for row in rows:
            heights = []
            row_wrap = []
            for title, body in row:
                t_lines = wrap(title, "card", card_w - 28)
                b_lines = wrap(body, "body", card_w - 28)
                row_wrap.append((t_lines, b_lines))
                heights.append(12 + len(t_lines) * LINE_H["card"] + len(b_lines) * LINE_H["body"] + 12)
            row_heights.append(max(heights))
            wrapped.append(row_wrap)
        band_h = 12 + LINE_H["band"] + sum(row_heights) + (len(rows) - 1) * CARD_GAP + 12
        model.append({"kind": "band", "title": band_title, "y": y, "h": band_h,
                      "rows": row_heights, "wrapped": wrapped, "cols": cols, "card_w": card_w})
        y += band_h + BAND_GAP

    files_lines = [wrap(t, "body", inner_w - 40) for t in FILES_BOX[1]]
    files_h = 12 + LINE_H["band"] + sum(len(ln) for ln in files_lines) * LINE_H["body"] + 12
    model.append({"kind": "files", "title": FILES_BOX[0], "y": y, "h": files_h, "lines": files_lines})
    y += files_h + 22

    red_lines = [wrap(t, "note", inner_w - 40) for t in REDLINES[1]]
    red_h = 10 + LINE_H["band"] + sum(len(ln) for ln in red_lines) * LINE_H["note"] + 12
    model.append({"kind": "red", "title": REDLINES[0], "y": y, "h": red_h, "lines": red_lines})
    y += red_h + 22

    foot_lines = wrap(FOOT, "foot", inner_w)
    foot_h = len(foot_lines) * LINE_H["foot"] + 6
    return model, {"header_h": header_h, "foot_lines": foot_lines, "foot_h": foot_h,
                   "bottom": y, "inner_w": inner_w}


def main():
    missing = check_glyphs()
    if missing:
        print("缺字檢查（这些字沒有字型可畫，要改措辭）:", missing)
        return 3
    print("缺字檢查：通過（無方框風險）")

    model, meta = layout()
    H = int(meta["bottom"] + meta["foot_h"] + 10)
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)
    body_font = CHAIN[0][1]

    # 標題
    y = 26
    draw_mixed(draw, PAD_X, y, TITLE, "title", INK)
    y += LINE_H["title"] + 8
    for line in wrap(SUBTITLE, "sub", meta["inner_w"]):
        draw_mixed(draw, PAD_X, y, line, "sub", MUTED)
        y += LINE_H["sub"]

    # bands
    for node in model:
        x0, y0 = PAD_X, node["y"]
        x1, y1 = W - PAD_X, node["y"] + node["h"]
        if node["kind"] == "band":
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=BAND_FILL, outline=BORDER, width=2)
            draw_mixed(draw, x0 + 18, y0 + 11, node["title"], "band", ACCENT)
            cy = y0 + 12 + LINE_H["band"]
            for row_h, row_wrap in zip(node["rows"], node["wrapped"]):
                cx = x0 + 14
                for t_lines, b_lines in row_wrap:
                    cw = node["card_w"]
                    fill = KEY if t_lines[0].startswith("adaptive_v1") or t_lines[0].startswith("tools/diagnostic_kb") else CARD_FILL
                    draw.rounded_rectangle([cx, cy, cx + cw, cy + row_h], radius=10, fill=fill,
                                           outline=BORDER, width=1)
                    ty = cy + 9
                    for line in t_lines:
                        draw_mixed(draw, cx + 14, ty, line, "card", INK)
                        ty += LINE_H["card"]
                    for line in b_lines:
                        draw_mixed(draw, cx + 14, ty, line, "body", MUTED)
                        ty += LINE_H["body"]
                    cx += cw + CARD_GAP
                cy += row_h + CARD_GAP
        elif node["kind"] == "files":
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=ACCENT_SOFT, outline=ACCENT, width=2)
            draw_mixed(draw, x0 + 18, y0 + 12, node["title"], "band", ACCENT)
            ty = y0 + 12 + LINE_H["band"]
            for lines in node["lines"]:
                for line in lines:
                    draw_mixed(draw, x0 + 20, ty, line, "body", INK)
                    ty += LINE_H["body"]
        else:
            draw.rounded_rectangle([x0, y0, x1, y1], radius=14, fill=AMBER, outline=(226, 196, 130), width=2)
            draw_mixed(draw, x0 + 18, y0 + 10, node["title"], "band", (122, 78, 12))
            ty = y0 + 10 + LINE_H["band"]
            for lines in node["lines"]:
                for line in lines:
                    draw_mixed(draw, x0 + 20, ty, line, "note", (92, 60, 8))
                    ty += LINE_H["note"]

    # 層間箭頭
    bands = [n for n in model if n["kind"] == "band"]
    for a, b in zip(bands, bands[1:]):
        ax = W / 2
        ay0 = a["y"] + a["h"] + 4
        ay1 = b["y"] - 4
        draw.line([ax, ay0, ax, ay1], fill=ACCENT, width=3)
        draw.polygon([(ax - 7, ay1 - 10), (ax + 7, ay1 - 10), (ax, ay1)], fill=ACCENT)

    # 右側回饋線：外殼 → 自適應研究
    top = bands[2]["y"] + 24
    bot = bands[3]["y"] + bands[3]["h"] / 2
    rx = W - 12
    draw.line([rx, bot, rx, top], fill=(176, 108, 20), width=3)
    draw.polygon([(rx - 10, top + 8), (rx + 10, top + 8), (rx, top - 2)], fill=(176, 108, 20))
    label = "事件指紋→只推事件；KB 建議→提案"
    lines = wrap(label, "note", 620)
    lab = lines[0]
    lab_w = text_width(lab, "note")
    gap_y = (bands[2]["y"] + bands[2]["h"] + bands[3]["y"]) / 2
    draw_mixed(draw, rx - 10 - lab_w, gap_y - LINE_H["note"] / 2, lab, "note", (122, 78, 12))

    # 頁腳
    fy = meta["bottom"] + 4
    for line in meta["foot_lines"]:
        draw_mixed(draw, PAD_X, fy, line, "foot", MUTED)
        fy += LINE_H["foot"]

    out = sys.argv[1] if len(sys.argv) > 1 else "architecture.png"
    img.save(out)
    print("SAVED", os.path.abspath(out), img.size, "最長邊", max(img.size))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
