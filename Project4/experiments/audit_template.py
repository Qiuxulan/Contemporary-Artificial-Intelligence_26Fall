"""Protect the original preamble, heading texts/order, and cover layout."""
import re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def audit(report):
    original=(ROOT/'report/template.original.tex').read_text()
    candidate=Path(report).read_text()
    assert original.split('\\begin{document}')[0]==candidate.split('\\begin{document}')[0], 'Preamble/format changed'
    pattern=r'\\(?:sub)*section\{[^}]*\}'
    assert re.findall(pattern,original)==re.findall(pattern,candidate), 'Section/subsection names or order changed'
    protected=['\\begin{center}','\\end{center}','\\begin{tabular}{rlrl}','\\vspace{0.5cm}','\\vspace{0.3cm}']
    for text in protected:assert text in candidate, f'Cover structure changed: {text}'
    prohibited=['\\newgeometry','\\linespread','\\fontsize','\\setstretch','\\renewcommand{\\baselinestretch}', '\\titlespacing', '\\enlargethispage']
    body=candidate.split('\\begin{document}',1)[1]
    for text in prohibited:assert text not in body, f'Format override in body: {text}'
    return {'preamble_identical':True,'heading_names_and_order_identical':True,'cover_structure_preserved':True,'body_format_overrides_absent':True}

if __name__=='__main__':
    import sys,json
    print(json.dumps(audit(sys.argv[1]),indent=2))
