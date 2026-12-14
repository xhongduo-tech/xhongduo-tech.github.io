"""Plot a synthetic two-parameter loss surface for the masthead."""
from math import exp, sin, cos
from pathlib import Path


def point(u, v):
    x, y = (u - .5) * 2, (v - .5) * 2
    def hill(a, b, w, h):
        return exp(-((x-a)/w)**2-((y-b)/h)**2)
    z = (181*hill(-.22, -.21, .38, .44) + 108*hill(.55, -.56, .32, .31)
         + 72*hill(-.61, .58, .43, .31) + 53*hill(.62, .60, .38, .35)
         + 12*sin(5*x-2*y) * cos(3*y) + 8*cos(5*x+4*y))
    return f'{300+166*x-111*y:.1f},{235+47*x+65*y-z:.1f}'


def surface():
    # Render strips from back to front. Each strip hides the grid behind it.
    yield '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 600 386">'
    yield '''<defs>
    <linearGradient id="shade" x2="0" gradientUnits="userSpaceOnUse" y1="10" y2="360">
      <stop stop-color="#cedeff"/><stop offset=".55" stop-color="#eef5ff"/><stop offset="1" stop-color="white"/>
    </linearGradient>
    </defs>'''
    yield '<g stroke="#215eee" stroke-width=".76" stroke-linejoin="round">'
    nu, nv = 72, 48
    rows = [[point(i/nu, j/nv) for i in range(nu+1)] for j in range(nv+1)]
    for a, b in zip(rows, rows[1:]):
        yield f'<path fill="url(#shade)" d="M{" ".join(a+b[::-1])}Z"/>'
        yield '<path fill="none" d="' + ''.join(f'M{x} {y}' for x,y in zip(a[1:-1],b[1:-1])) + '"/>'
    yield '</g></svg>'


if __name__ == '__main__':
    dest = Path(__file__).resolve().parents[1] / 'static/art/landscape.svg'
    dest.write_text('\n'.join(surface()) + '\n')
