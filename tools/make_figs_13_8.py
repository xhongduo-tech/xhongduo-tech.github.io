"""Three capabilities in the fictional A17 review. No remote services."""
from pathlib import Path

out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 380" style="min-width:0" '
       'role="img" aria-label="公开页面与个人预约供核对。读取角色不具备外发权限。">',
       '<path class="vb" d="M300 91L155 275"/>',
       '<path class="lnd" d="M420 91L565 275 M245 320H475"/>']
for x,y,w,s,css in [(360,54,254,"外部活动页","cb"),(135,320,220,"本人预约","ca"),
                    (585,320,220,"发送通知","cw")]:
    out.append(f'<rect class="{css}" x="{x-w/2}" y="{y-36}" width="{w}" height="72" rx="12"/>')
    out.append(f'<text class="tc" x="{x}" y="{y+9}" style="font-size:28px">{s}</text>')
for x,y in [(492,182),(360,320)]:
    out.append(f'<path class="vb2" d="M{x-12} {y-12}l24 24 m0 -24l-24 24"/>')
out.append('<text class="tc" x="360" y="210" style="font-size:27px">只读核对</text></svg>')
p = Path(__file__).resolve().parents[1] / "content/book/13-8/figs/roles.svg"
p.parent.mkdir(exist_ok=True, parents=True)
p.write_text("".join(out)+"\n")
