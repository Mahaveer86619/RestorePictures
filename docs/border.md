# Why border trimming is off by default

A print has a paper margin that is not part of the photograph, so trimming it
looks like an easy win. On these scans it is not, and the failure mode is
destructive rather than cosmetic.

## What went wrong

The first version called a row or column "paper" when it was bright and neutral.
Sweeping the thresholds on the real scan produced crops with `bottom = 1388` on
an image 1692 tall — **304 rows of sunlit concrete floor**, the least damaged
part of the photograph, classified as margin and cut off.

The second version added a flatness gate, reasoning that paper is smooth while
real content carries shadow detail. Measured on the actual scan:

| Region | mean L | std |
| --- | --- | --- |
| bottom paper margin (rows 1612-1691) | 203-221 | **29-39** |
| sunlit floor (rows 1300-1600) | 210-235 | **19-27** |

The hypothesis was backwards. The paper margin is *stained*, so it varies more
than the smooth sunlit floor. Brightness does not separate them, chroma does not,
and variance separates them the wrong way.

## What it does now

The flatness gate stays, because it prevents the catastrophic crop, but the
default is off. With it enabled the detector trims a clean margin where one
exists — the right edge of the test print separates cleanly, `brightfrac` falling
from 65% to 42% and `std` jumping from 31 to 80 across the boundary — and
declines to trim where the boundary is ambiguous.

Enable it per run:

```powershell
.\.venv\Scripts\python.exe -m restorepictures restore --trim
```

`test_border.py` pins the regression: bright textured content must keep at least
85% of its area.

## If you want the margin gone

Crop it deliberately. The margin is a physical property of each print and a human
can see it in a second; an algorithm working from one scan cannot distinguish it
from a bright wall or a concrete floor without more context than it has.
