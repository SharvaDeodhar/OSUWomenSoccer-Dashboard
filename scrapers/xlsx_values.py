"""Keep the workbook's calculated values when a script saves it with openpyxl.

openpyxl keeps every formula but drops the last calculated value of each formula cell. Excel recalculates when
the file is opened, but anything that reads the file without Excel (pandas, the prediction model, the dashboard,
the daily GitHub job) then sees empty cells.

The scrapers only rebuild their own tabs, and no formula elsewhere in the workbook refers to those tabs, so every
other formula's last value is still correct. These two functions save those values before the openpyxl save and
write them back into the saved file:

    saved = formula_values(path, skip=OWNED_TABS)
    ...  wb.save(path)  ...
    restore_formula_values(path, saved)
"""
from __future__ import annotations
import datetime as dt, os, posixpath, shutil, tempfile, zipfile
from lxml import etree
from openpyxl import load_workbook
from openpyxl.utils.datetime import to_excel

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "rel": "http://schemas.openxmlformats.org/package/2006/relationships"}


def formula_values(path, skip=()) -> dict[str, dict[str, object]]:
    """{sheet: {cell: last calculated value}} for every formula cell that has one, outside the `skip` tabs."""
    wf = load_workbook(path, read_only=True)
    wv = load_workbook(path, read_only=True, data_only=True)
    out = {}
    for ws in wf.worksheets:
        if ws.title in skip:
            continue
        vals = {}
        for rf, rv in zip(ws.iter_rows(), wv[ws.title].iter_rows()):
            for cf, cv in zip(rf, rv):
                if isinstance(cf.value, str) and cf.value.startswith("=") and cv.value is not None:
                    vals[cf.coordinate] = cv.value
        if vals:
            out[ws.title] = vals
    wf.close(); wv.close()
    return out


def _sheet_paths(z: zipfile.ZipFile) -> dict[str, str]:
    """sheet name -> its XML file inside the xlsx."""
    wbx = etree.fromstring(z.read("xl/workbook.xml"))
    rels = etree.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels.findall("rel:Relationship", NS)}
    out = {}
    for s in wbx.find("m:sheets", NS):
        t = target[s.get(f"{{{NS['r']}}}id")]
        out[s.get("name")] = t.lstrip("/") if t.startswith("/") else posixpath.normpath(posixpath.join("xl", t))
    return out


def _set_value(c, v):
    for old in c.findall("m:v", NS):
        c.remove(old)
    ve = etree.SubElement(c, f"{{{NS['m']}}}v")
    if isinstance(v, bool):
        c.set("t", "b"); ve.text = "1" if v else "0"
    elif isinstance(v, (int, float)):
        c.attrib.pop("t", None); ve.text = repr(float(v)) if isinstance(v, float) else str(v)
    elif isinstance(v, (dt.datetime, dt.date)):
        c.attrib.pop("t", None); ve.text = repr(float(to_excel(v)))
    elif isinstance(v, str) and v.startswith("#") and v.rstrip("!?/0").upper() in {"#N/A", "#VALUE", "#REF", "#DIV", "#NUM", "#NAME", "#NULL"}:
        c.set("t", "e"); ve.text = v
    else:
        c.set("t", "str"); ve.text = str(v)


def restore_formula_values(path, saved: dict[str, dict[str, object]]) -> int:
    """Write the saved values back into the formula cells of the file at `path`. Returns how many were restored."""
    n = 0
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx", dir=os.path.dirname(os.path.abspath(path)))
    tmp.close()
    with zipfile.ZipFile(path) as zin, zipfile.ZipFile(tmp.name, "w", zipfile.ZIP_DEFLATED) as zout:
        paths = _sheet_paths(zin)
        todo = {paths[name]: vals for name, vals in saved.items() if name in paths}
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename in todo:
                vals = todo[item.filename]
                root = etree.fromstring(data)
                for c in root.iter(f"{{{NS['m']}}}c"):
                    if c.find("m:f", NS) is not None and c.get("r") in vals:
                        _set_value(c, vals[c.get("r")]); n += 1
                data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
            zout.writestr(item, data)
    shutil.move(tmp.name, path)
    return n
