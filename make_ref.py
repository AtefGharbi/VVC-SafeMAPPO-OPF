import re, shutil, os, zipfile
W='xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
def sty(sid, name, typ="paragraph", based=None, ppr="", rpr="", nxt=None, qf=True):
    b = f'<w:basedOn w:val="{based}"/>' if based else ""
    n = f'<w:next w:val="{nxt}"/>' if nxt else ""
    return f'<w:style w:type="{typ}" w:styleId="{sid}"><w:name w:val="{name}"/>{b}{n}{"<w:qFormat/>" if qf else ""}<w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>' if typ=="paragraph" else f'<w:style w:type="{typ}" w:styleId="{sid}"><w:name w:val="{name}"/>{b}<w:rPr>{rpr}</w:rPr></w:style>'
TNR='<w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman" w:eastAsia="Times New Roman"/>'
sz=lambda h: f'<w:sz w:val="{h}"/><w:szCs w:val="{h}"/>'
J='<w:jc w:val="both"/>'
SP=lambda b=0,a=0: f'<w:spacing w:before="{b}" w:after="{a}" w:line="240" w:lineRule="auto"/>'
styles=[
 sty("Normal","Normal",ppr=SP()+J,rpr=TNR+sz(20)),
 sty("BodyText","Body Text","paragraph","Normal",ppr=SP()+'<w:ind w:firstLine="200"/>'+J),
 sty("FirstParagraph","First Paragraph","paragraph","BodyText",nxt="BodyText"),
 sty("Compact","Compact","paragraph","BodyText",ppr=SP()+'<w:ind w:firstLine="0"/>'),
 sty("Title","Title","paragraph","Normal",ppr=SP(0,200)+'<w:jc w:val="left"/>',rpr=sz(44)+'<w:color w:val="1F3864"/>'),
 sty("Subtitle","Subtitle","paragraph","Normal",ppr=SP(0,120),rpr=sz(20)),
 sty("Author","Author","paragraph","Normal",ppr=SP(0,120)+'<w:jc w:val="left"/>',rpr=sz(20)),
 sty("Date","Date","paragraph","Normal",ppr=SP(),rpr=sz(16)),
 sty("AbstractTitle","Abstract Title","paragraph","Normal",ppr=SP(),rpr='<w:b/>'+sz(18)),
 sty("Abstract","Abstract","paragraph","Normal",ppr=SP(0,120)+J,rpr=sz(18)),
 sty("Bibliography","Bibliography","paragraph","Normal",rpr=sz(16)),
 sty("Heading1","heading 1","paragraph","Normal",nxt="FirstParagraph",ppr=SP(200,80)+'<w:keepNext/><w:jc w:val="left"/><w:outlineLvl w:val="0"/>',rpr='<w:b/><w:color w:val="1F3864"/>'+sz(20)),
 sty("Heading2","heading 2","paragraph","Normal",nxt="FirstParagraph",ppr=SP(120,40)+'<w:keepNext/><w:jc w:val="left"/><w:outlineLvl w:val="1"/>',rpr='<w:i/>'+sz(20)),
 sty("Heading3","heading 3","paragraph","Normal",nxt="FirstParagraph",ppr=SP(80,0)+'<w:keepNext/><w:outlineLvl w:val="2"/>',rpr='<w:i/>'+sz(20)),
 sty("BlockText","Block Text","paragraph","Normal",ppr=SP(60,60),rpr=sz(18)),
 sty("FootnoteText","footnote text","paragraph","Normal",rpr=sz(16)),
 sty("Caption","caption","paragraph","Normal",ppr=SP(60,120)+J,rpr=sz(16)),
 sty("TableCaption","Table Caption","paragraph","Caption",ppr=SP(120,60)+'<w:keepNext/><w:jc w:val="center"/>',rpr=sz(16)),
 sty("ImageCaption","Image Caption","paragraph","Caption",ppr=SP(40,160)+J,rpr=sz(16)),
 sty("Figure","Figure","paragraph","Normal",ppr=SP(120,0)+'<w:keepNext/><w:jc w:val="center"/>'),
 sty("CaptionedFigure","Captioned Figure","paragraph","Figure"),
 sty("Algorithm","Algorithm","paragraph","Normal",ppr=SP(0,0)+'<w:ind w:left="0" w:firstLine="0"/><w:jc w:val="left"/>',rpr=sz(17)),
 sty("TableText","Table Text","paragraph","Normal",ppr=SP()+'<w:jc w:val="left"/>',rpr=sz(15)),
 sty("Reference","Reference","paragraph","Normal",ppr=SP(0,20)+'<w:ind w:left="300" w:hanging="300"/>'+J,rpr=sz(15)),
 sty("Bio","Bio","paragraph","Normal",rpr=sz(16)),
 sty("DefaultParagraphFont","Default Paragraph Font","character",qf=False),
 sty("BodyTextChar","Body Text Char","character"),
 sty("VerbatimChar","Verbatim Char","character",rpr='<w:rFonts w:ascii="Consolas" w:hAnsi="Consolas"/>'+sz(16)),
 sty("Hyperlink","Hyperlink","character",rpr='<w:color w:val="1F3864"/>'),
 sty("FootnoteReference","footnote reference","character",rpr='<w:vertAlign w:val="superscript"/>'),
]
table='''<w:style w:type="table" w:default="1" w:styleId="Table"><w:name w:val="Table"/><w:pPr><w:spacing w:before="0" w:after="0"/><w:jc w:val="left"/></w:pPr><w:rPr>'''+sz(15)+'''</w:rPr><w:tblPr><w:tblInd w:w="0" w:type="dxa"/><w:tblBorders><w:top w:val="single" w:sz="6" w:space="0" w:color="000000"/><w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/></w:tblBorders><w:tblCellMar><w:top w:w="10" w:type="dxa"/><w:left w:w="50" w:type="dxa"/><w:bottom w:w="10" w:type="dxa"/><w:right w:w="50" w:type="dxa"/></w:tblCellMar></w:tblPr><w:tblStylePr w:type="firstRow"><w:rPr><w:b/></w:rPr><w:tblPr/><w:tcPr><w:tcBorders><w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/></w:tcBorders></w:tcPr></w:tblStylePr></w:style>'''
xml=f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:styles {W}><w:docDefaults><w:rPrDefault><w:rPr>{TNR}{sz(20)}<w:lang w:val="en-US"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr>{SP()}</w:pPr></w:pPrDefault></w:docDefaults>'+"".join(styles)+table+'</w:styles>'
open('ref/word/styles.xml','w').write(xml)
os.chdir('ref'); 
with zipfile.ZipFile('../reference.docx','w',zipfile.ZIP_DEFLATED) as z:
    for root,_,files in os.walk('.'):
        for f in files:
            p=os.path.join(root,f); z.write(p, os.path.relpath(p,'.'))
print('ref ok')
