"""读取业务人员手里的表。支持 CSV 与 xlsx，不需要额外的包。"""

from __future__ import annotations

import io
import re
import threading
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

MAX_BYTES = 200 * 2**20
_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}


class TableError(ValueError):
    """表格无法使用。消息直接给业务人员看。"""


def _sheet(raw):
    """读取 xlsx 的第一张表。只取值，不执行公式。"""
    try:
        book = zipfile.ZipFile(io.BytesIO(raw))
        if sum(i.file_size for i in book.infolist()) > 5 * MAX_BYTES:
            raise TableError("这个 Excel 文件解开后太大，请只保留需要的那张表。")
        names = book.namelist()
        sheets = sorted(
            (n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
            key=lambda n: int(re.findall(r"\d+", n)[-1]),
        )
        if not sheets:
            raise TableError("这个 Excel 文件里没有找到表格。")
        shared = []
        if "xl/sharedStrings.xml" in names:
            for item in ElementTree.fromstring(book.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in item.iter(f"{{{_NS['m']}}}t")))
        rows = []
        for row in ElementTree.fromstring(book.read(sheets[0])).iter(f"{{{_NS['m']}}}row"):
            cells = {}
            for cell in row.findall("m:c", _NS):
                letters = re.match(r"[A-Z]+", cell.get("r", "A")).group()
                col = 0
                for ch in letters:
                    col = col * 26 + ord(ch) - 64
                value = cell.find("m:v", _NS)
                if cell.get("t") == "inlineStr":
                    text = "".join(t.text or "" for t in cell.iter(f"{{{_NS['m']}}}t"))
                elif value is None:
                    text = None
                elif cell.get("t") == "s":
                    text = shared[int(value.text)]
                else:
                    text = value.text
                cells[col - 1] = text
            rows.append(cells)
    except (zipfile.BadZipFile, ElementTree.ParseError, IndexError, KeyError) as exc:
        raise TableError("这个 Excel 文件打不开，请另存为 CSV 再试。") from exc
    rows = [r for r in rows if any(v not in (None, "") for v in r.values())]
    if len(rows) < 2:
        raise TableError("表里没有数据。第一行应是列名，下面是数据。")
    width = max(max(r) for r in rows) + 1
    head = [str(rows[0].get(i) or f"第{i + 1}列").strip() for i in range(width)]
    frame = pd.DataFrame([[r.get(i) for i in range(width)] for r in rows[1:]], columns=head)
    return _tidy(frame, excel=True)


def as_number(col):
    """把写成文字的数当数来读，返回 (去掉空白的文字, 读出来的数, 像不像数字列)。“1,200”“35%”都算数，“007”这种编号不算。"""
    text = col.astype("string").str.strip()
    text = text.mask(text.isin(["", "-", "NA", "N/A", "nan", "NaN", "null", "NULL", "无"]))
    plain = text.str.replace(",", "", regex=False).str.replace(r"[%％]$", "", regex=True)
    number = pd.to_numeric(plain, errors="coerce")
    most = text.notna().any() and number.notna().sum() >= 0.98 * text.notna().sum()
    return text, number, "编号" if most and text.str.fullmatch(r"0\d+").fillna(False).any() else "数字" if most else "文字"


def _tidy(frame, excel=False):
    frame.columns = [str(c).strip() for c in frame.columns]
    if frame.columns.duplicated().any():
        twice = frame.columns[frame.columns.duplicated()][0]
        raise TableError(f"有两列都叫“{twice}”，请改成不同的名字。")
    for name in frame.columns:
        col = frame[name]
        if pd.api.types.is_numeric_dtype(col):
            continue
        text, number, kind = as_number(col)
        if kind != "文字":
            frame[name] = text.astype(object) if kind == "编号" else number.astype(float)
        else:
            frame[name] = text.astype(object).where(text.notna(), None)
    if excel:
        for name in frame.columns:
            col = frame[name]
            if (pd.api.types.is_numeric_dtype(col) and re.search(r"日期|时间|date|time|day", name, re.I)
                    and col.notna().any() and col.dropna().between(20000, 80000).all()):
                frame[name] = pd.Timestamp("1899-12-30") + pd.to_timedelta(col, unit="D").dt.round("s")
    return frame.dropna(how="all").reset_index(drop=True)


def read_table(source, name=""):
    """读入路径或字节，返回整理过的表。"""
    if isinstance(source, pd.DataFrame):
        return _tidy(source.copy())
    if isinstance(source, (str, Path)):
        name = name or str(source)
        source = Path(source).read_bytes()
    if len(source) > MAX_BYTES:
        raise TableError("文件超过 200 MB，请先只保留最近两三年的数据。")
    if source[:4] == b"PK\x03\x04":
        return _sheet(source)
    if source[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        raise TableError("这是旧版 Excel（.xls），请另存为 .xlsx 或 CSV。")
    for code in ("utf-8-sig", "gb18030", "utf-16"):
        try:
            text = source.decode(code)
            break
        except UnicodeError:
            continue
    else:
        raise TableError("看不懂这个文件的编码，请另存为 UTF-8 格式的 CSV。")
    first = text.split("\n", 1)[0]
    sep = max([",", "\t", ";", "|"], key=first.count)
    try:
        frame = pd.read_csv(io.StringIO(text), sep=sep, skipinitialspace=True, low_memory=False)
    except (ValueError, pd.errors.ParserError) as exc:
        raise TableError("表格格式不整齐，请检查是否每一行的列数都相同。") from exc
    if len(frame) < 1 or not len(frame.columns):
        raise TableError("表里没有数据。第一行应是列名，下面是数据。")
    return _tidy(frame)


def as_time(col):
    """能整列看成日期时返回日期列，否则返回 None。"""
    if pd.api.types.is_datetime64_any_dtype(col):
        return pd.Series(col).dt.tz_localize(None) if getattr(col.dt, "tz", None) else pd.Series(col)
    known = col.dropna()
    if known.empty:
        return None
    if pd.api.types.is_numeric_dtype(col):
        # 形如 20240131 或 202401 的整数日期
        whole = known.astype(float)
        if not (whole == whole.round()).all():
            return None
        for low, high, fmt in ((19900101, 20991231, "%Y%m%d"), (199001, 209912, "%Y%m")):
            if whole.between(low, high).all():
                text = col.map(lambda v: str(int(v)) if v == v and v is not None else None)
                out = pd.to_datetime(text, format=fmt, errors="coerce")
                return out if out.notna().sum() >= 0.98 * len(known) else None
        return None
    sample = known.astype(str).head(200)
    if not sample.str.contains(r"\d").all() or sample.str.fullmatch(r"\d{1,3}").any():
        return None
    text = col.astype("string").str.replace(r"[年月]", "-", regex=True).str.replace("日", " ", regex=False)
    text = text.str.strip().str.rstrip("-")
    out = pd.to_datetime(text, errors="coerce", format="mixed")
    if out.notna().sum() < 0.95 * len(known) or not out.dropna().dt.year.between(1970, 2100).all():
        return None
    return out.dt.tz_localize(None) if out.dt.tz is not None else out


def numeric(col):
    return pd.api.types.is_numeric_dtype(col) and not pd.api.types.is_bool_dtype(col)


def finite(values):
    out = np.asarray(values, dtype=float)
    return np.where(np.isfinite(out), out, np.nan)


def step_of(times):
    """相邻两期的间隔：返回 (种类, 秒数)。"""
    unique = pd.Series(pd.unique(times.dropna())).sort_values()
    if len(unique) < 3:
        return None, None
    gap = unique.diff().dropna().dt.total_seconds()
    common = float(gap.mode().iloc[0])
    if 27.5 * 86400 <= gap.median() <= 31.5 * 86400:
        return "月", None
    for word, seconds in (("天", 86400), ("周", 7 * 86400), ("小时", 3600)):
        if abs(common - seconds) < 1:
            return word, seconds
    return "期", common


_LOCAL = threading.local()


def calm():
    """每个模型只用一个线程，靠多个模型同时跑来提速。线程数限制只对当前线程有效，所以每个线程设一次。

    处理器被别的程序占满时，多线程的梯度提升会互相空等，慢几十倍。
    """
    if not getattr(_LOCAL, "calm", False):
        threadpool_limits(limits=1)
        _LOCAL.calm = True
