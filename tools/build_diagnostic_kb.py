"""產生 NeuroRSA 的診斷知識庫正典檔（離線、無外部依賴、可重現）。

來源：Jack 提供的《Neural Network Diagnostic Knowledge Base》單檔 HTML。
規則資料在該檔的 <script> 裡（`const groups=[...]`）；本腳本把它連同
紀律、優先序、規則正式規格欄位、參考文獻一起正規化成一份 JSON 正典，
供 tools/diagnostic_kb.py 查詢、也給自轉（autoloop）當診斷依據。

用法：
    python tools/build_diagnostic_kb.py <來源.html> [輸出.json]
預設輸出 knowledge/diagnostic_kb_v1.json。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import pathlib
import re
import sys

SCHEMA_VERSION = 1


def balanced(src: str, start: int) -> str:
    """取 src[start]（'[' 或 '{'）到配對閉合；字串內的括號不計。"""
    open_c = src[start]
    close_c = {"[": "]", "{": "}"}[open_c]
    depth = 0
    in_str = None
    escaped = False
    i = start
    while i < len(src):
        c = src[i]
        if in_str:
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == in_str:
                in_str = None
        elif c in ('"', "'"):
            in_str = c
        elif c == open_c:
            depth += 1
        elif c == close_c:
            depth -= 1
            if depth == 0:
                return src[start:i + 1]
        i += 1
    raise ValueError(f"未配對的起始位置 {start}")


def js_var(script: str, name: str):
    """JS 常數 → Python 物件。實測地雷：groups 是合法 JSON，
    curves 用的是**未加引號的 JS 字面量**（單引號字串、裸 key），
    所以要做容錯，不能假設整個<script>都是 JSON。"""
    m = re.search(r"const\s+" + re.escape(name) + r"\s*=\s*", script)
    if not m:
        raise ValueError(f"來源裡找不到 const {name}")
    raw = balanced(script, m.end())
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        fixed = re.sub(r'([{,]\s*)([A-Za-z_$][\w$]*)(\s*:)', r'\1"\2"\3', raw)
        fixed = re.sub(r"'((?:[^'\\]|\\.)*)'", lambda mm: '"' + mm.group(1).replace('"', '\\"') + '"', fixed)
        return json.loads(fixed)


def strip_tags(fragment: str) -> str:
    text = re.sub(r"<[^>]+>", " ", fragment)
    return re.sub(r"\s+", " ", text).strip()


def section(html: str, heading: str) -> str:
    parts = re.split(r"<section[^>]*>", html)
    for part in parts:
        if heading in part[:400]:
            return part
    return ""


def table_rows(fragment: str) -> list[list[str]]:
    rows = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", fragment, re.S | re.I):
        cells = [strip_tags(c) for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", tr, re.S | re.I)]
        if cells:
            rows.append(cells)
    return rows


def sentences(fragment: str, keyword: str) -> list[str]:
    for chunk in re.split(r"<p[^>]*>", fragment):
        if keyword in chunk:
            text = strip_tags(chunk.split("</p>")[0])
            return [s.strip() for s in re.split(r"[。]", text) if len(s.strip()) >= 6]
    return []


def build(source: pathlib.Path) -> dict:
    html = source.read_text("utf-8")
    script = max(re.findall(r"<script[^>]*>(.*?)</script>", html, re.S | re.I), key=len)
    groups = js_var(script, "groups")
    curves = js_var(script, "curves")

    usage = section(html, "使用方法")
    arch = section(html, "自適應訓練系統架構")
    refs = section(html, "研究參考")

    rules = [dict(r, group=g["id"], group_title=g["title"])
             for g in groups for r in g["rules"]]
    rule_ids = [r["id"] for r in rules]
    if len(set(rule_ids)) != len(rule_ids):
        raise ValueError("規則 id 不唯一")
    for r in rules:
        for key in ("id", "obs", "cause", "test", "act"):
            if not str(r.get(key, "")).strip():
                raise ValueError(f"規則 {r.get('id')} 缺 {key}")

    priorities = [dict(zip(("priority", "domain", "action"), row))
                  for row in table_rows(arch) if row and row[0].startswith("P")]
    if not priorities:
        raise ValueError("來源的優先序表解析出 0 列")

    return {
        "schema_version": SCHEMA_VERSION,
        "kb_version": "v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "source": {
            "file": str(source.resolve()),
            "title": strip_tags((re.search(r"<title>(.*?)</title>", html, re.S | re.I) or ["", ""])[1]),
            "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "counts": {"groups": len(groups), "rules": len(rules)},
        },
        # 來源自己声明的使用紀律：這是工具的使用前提，不是附註。
        "discipline": sentences(usage, "待檢驗假設"),
        # 規則正式規格欄位（來源規定）：本 v1 只實作 obs/cause/test/act，
        # 其餘欄位是擴充點，不得假裝已經存在。
        "rule_spec_fields": sentences(arch, "規則正式規格"),
        "priorities": priorities,
        "groups": groups,
        "rules": rules,
        "curves": curves,
        "research_areas": [x.strip() for x in re.split(r"[、,]", strip_tags(arch.split("研究領域")[1])[:900]) if x.strip()],
        "references": [strip_tags(li) for li in re.findall(r"<li[^>]*>(.*?)</li>", refs, re.S | re.I)],
    }


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    source = pathlib.Path(sys.argv[1])
    out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else (
        pathlib.Path(__file__).resolve().parents[1] / "knowledge" / "diagnostic_kb_v1.json")
    kb = build(source)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(kb, ensure_ascii=False, indent=1), "utf-8")
    print("WROTE", out, out.stat().st_size, "bytes")
    print("groups", kb["source"]["counts"]["groups"], "rules", kb["source"]["counts"]["rules"],
          "priorities", len(kb["priorities"]), "discipline", len(kb["discipline"]),
          "references", len(kb["references"]))
    print("首條紀律:", kb["discipline"][0] if kb["discipline"] else "(無)")
    print("優先序:", [(p["priority"], p["domain"]) for p in kb["priorities"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
