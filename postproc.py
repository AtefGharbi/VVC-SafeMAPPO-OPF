import sys, re, zipfile, shutil
src, dst = sys.argv[1], sys.argv[2]
zin = zipfile.ZipFile(src)
doc = zin.read("word/document.xml").decode("utf8")
PG = '<w:pgSz w:w="12240" w:h="15840"/><w:pgMar w:top="1008" w:right="979" w:bottom="1008" w:left="979" w:header="576" w:footer="576" w:gutter="0"/>'
def sect(ncols, cont=True):
    return ('<w:sectPr>' + ('<w:type w:val="continuous"/>' if cont else '') + PG +
            f'<w:cols w:num="{ncols}" w:space="288"/></w:sectPr>')
# markers are paragraphs whose only text is @@ONECOL@@ / @@TWOCOL@@
pat = re.compile(r'<w:p>(?:(?!<w:p>).)*?@@(ONECOL|TWOCOL)@@.*?</w:p>', re.S)
state = [1]   # document starts single-column (front matter)
def rep(m):
    kind = m.group(1)
    cur = state[0]
    state[0] = 1 if kind == "ONECOL" else 2
    return f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="20" w:lineRule="exact"/>{sect(cur)}</w:pPr></w:p>'
doc = pat.sub(rep, doc)
# final section
doc = re.sub(r'<w:sectPr\s*/>(\s*</w:body>)', lambda m: sect(state[0], cont=True) + m.group(1), doc)
doc = re.sub(r'<w:sectPr>(?:(?!<w:sectPr>).)*?</w:sectPr>(\s*</w:body>)', lambda m: sect(state[0], cont=True) + m.group(1), doc, flags=re.S)
# table paragraphs -> TableText
def tbl(m):
    t = m.group(0)
    t = re.sub(r'<w:pStyle w:val="Compact"\s*/>', '<w:pStyle w:val="TableText"/>', t)
    t = re.sub(r'<w:tblW [^>]*/>', '<w:tblW w:w="5000" w:type="pct"/>', t)
    t = re.sub(r'(<m:r>(?:<m:rPr>(?:(?!</m:rPr>).)*</m:rPr>|<m:rPr\s*/>)?)', r'\1<w:rPr><w:sz w:val="15"/><w:szCs w:val="15"/></w:rPr>', t)
    return t
doc = re.sub(r'<w:tbl>.*?</w:tbl>', tbl, doc, flags=re.S)
# math font size ~9.5pt outside tables
doc = re.sub(r'(<m:r>(?:<m:rPr>(?:(?!</m:rPr>).)*</m:rPr>|<m:rPr\s*/>)?)(?!<w:rPr>|<m:rPr)', r'\1<w:rPr><w:sz w:val="19"/><w:szCs w:val="19"/></w:rPr>', doc)
# schema-order fixes for pandoc output
doc = re.sub(r'<m:sty m:val="([^"]+)"\s*/><m:scr m:val="([^"]+)"\s*/>', r'<m:scr m:val="\2"/><m:sty m:val="\1"/>', doc)
doc = re.sub(r'(<m:endChr [^>]*/>)(<m:sepChr [^>]*/>)', r'\2\1', doc)
doc = re.sub(r'(<m:nor\s*/>)<m:sty m:val="[^"]+"\s*/>', r'\1', doc)
doc = re.sub(r'<w:pPr>(<w:numPr>(?:(?!</w:numPr>).)*</w:numPr>)(<w:pStyle [^>]*/>)', r'<w:pPr>\2\1', doc)
doc = re.sub(r'<w:jc w:val="start"\s*/>(</w:tblPr>)', r'\1', doc)
doc = doc.replace('<w:jc w:val="start" />', '<w:jc w:val="left" />')
def fix(name, data):
    if name == "word/document.xml":
        return doc.encode("utf8")
    t = data.decode("utf8", errors="ignore") if name.endswith(".xml") else None
    if t is None:
        return data
    if name == "word/settings.xml":
        t = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
             'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"><w:defaultTabStop w:val="720"/>'
             '<w:characterSpacingControl w:val="doNotCompress"/><w:footnotePr><w:footnote w:id="-1"/><w:footnote w:id="0"/></w:footnotePr>'
             '<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>'
             '<m:mathPr><m:mathFont m:val="Cambria Math"/></m:mathPr><w:themeFontLang w:val="en-US"/>'
             '<w:decimalSymbol w:val="."/><w:listSeparator w:val=","/></w:settings>')
    if name == "word/numbering.xml":
        t = re.sub(r'(<w:nsid w:val=")([0-9A-Fa-f]+)(")', lambda m: m.group(1) + m.group(2).rjust(8, "0")[-8:] + m.group(3), t)
    if name == "word/styles.xml":
        t = re.sub(r'<w:pPr>((?:(?!</w:pPr>).)*?)<w:keepNext\s*/>', r'<w:pPr><w:keepNext/>\1', t)
    if name == "[Content_Types].xml" and 'Extension="png"' not in t:
        t = t.replace('<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">',
                      '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="png" ContentType="image/png"/>', 1)
    return t.encode("utf8")
zout = zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    zout.writestr(it, fix(it.filename, zin.read(it.filename)))
zout.close()
print("postproc ok, final columns", state[0])
