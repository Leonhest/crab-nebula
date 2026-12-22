# The Crab Nebula in 3D

**[space.leonhesthaug.com](https://space.leonhesthaug.com)**: fly through the Crab Nebula in the browser. 19.1 million clouds of glowing gas, each placed by telescope measurements.

![Seen from Earth](pictures/earth.jpg)

| From the side | From inside |
|---|---|
| ![From the side](pictures/side.jpg) | ![From inside](pictures/inside.jpg) |

**[Download the model](https://github.com/Leonhest/crab-nebula/releases/latest)** (371 MB): point clouds (`.ply`, for Blender, MeshLab, CloudCompare) and the glow and dust as volumes (`.npy`).

## Data

| Telescope | What | Used for |
|---|---|---|
| Hubble, WFC3, February to April 2024, programme 17500 | 19 hours: F502N (ionised oxygen), F673N (sulphur), F631N (neutral oxygen), F547M (the glow) | width, height, fine detail, brightness |
| Hubble, WFPC2, 1999 and 2000, programme 8222 | F502N | how far the gas has moved in 24 years |
| CFHT, SITELLE, November 2020 (20BC02) and December 2022 to January 2023 (22BQ15) | 4.6 hours: a spectrum for every 0.32 arcseconds, blue-green and red | speed towards or away from us, which gives depth |
| Gaia DR3 | stars around the nebula and around the sky | lining up the pictures, the stars you see |

## Method

1. **Depth.** The gas has flown straight outwards since the star exploded in 1054, so distance is speed times time. The speed along our line of sight comes from the Doppler shift. The time comes from the motion between Hubble's old and new pictures: traced back, it starts in 1116 (68% range 1096 to 1117). That is later than the explosion because the gas has picked up speed.
2. **Detail.** Hubble's pictures are sharp but flat. The spectra have depth but are blurred by the air. `fuse.py` splits the light in every 0.16 arcsecond patch of Hubble's pictures between the speeds measured there, so the result agrees with both.
3. **Clouds.** `splat.py` finds the gas sheets from oxygen and sulphur together, so one thread has one depth in both, and turns them into small soft clouds with a position, a size and three amounts of light.
4. **Glow and dust.** The glow from Earth is Hubble's picture. In depth it is a reconstruction. Dust follows the dense gas, with its strength taken from how much it darkens the glow behind it.
5. **Colours.** Hubble colours follow the published photo, measured from the photo itself. The other looks are calculated from the wavelengths the gas sends out.

## Checks

- Against the 3D map published by [Martin, Milisavljevic and Drissen in 2021](https://arxiv.org/abs/2101.02709), made from another observation with other software (`build/compare/`): 91% of their gas has ours within 0.1 light years, and 83% of ours has theirs. With our depth turned back to front it is 16%.
- Against the spectra (`truth.py`): in a typical spot, 93% of the oxygen light and 87% of the sulphur light lies at the depth its measured speed gives.
- The zero point of the speeds comes from lines of Earth's own night sky, where the wavelengths are known exactly (`zero.py`).

## Not measured

- The distance, 6,500 light years, is uncertain by about 15%. Width and height follow it. Depth does not.
- How the glow is spread in depth, and depth detail finer than about 0.05 light years.
- The amount of dust is uncertain by about a third. Hydrogen light is estimated from oxygen and sulphur, with ratios measured in the spectra.
- About 4% of the gas light had no clear speed and is left out.
- The faint chimney on top lies outside Hubble's pictures. It comes from CFHT alone, so it is blurrier.

## Run it

    git clone https://github.com/Leonhest/crab-nebula && cd crab-nebula
    python3 -m http.server 8000 -d site        # http://localhost:8000

One HTML file with WebGL 2, no framework and no build step. The data (80 MB, packed by `tools/web.py`) is fetched from the web. Phones get merged clouds, 16 MB in all; `#light` and `#full` at the end of the address choose for yourself.

While something moves, the page draws only as many clouds as the graphics chip has time for. `order.py` sorts the clouds so that the first part of every block is a fair picture of all of it (priority sampling), and the faint clouds that are left stand in for the ones left out, so the light stays the same.

## Build it again

This needs about 27 GB of downloads and a strong machine. The scripts read and write in `/work`. Order:

1. `dl.py`, `dl2.py` to `dl5.py`, `dlch.py` to `dlch3.py`, `gaia.py`, `gaia2.py` (downloads); `fit.py`, `prep.py` (speeds in the 2020 cube)
2. `align.py`, `motion.py`, `motfit.py`, `calib.py`, `colour.py`, `stars.py`
3. `all.sh`, `zero.py`, `build2.sh`, `build3.sh`, `build4.sh`
4. `tojs2.py`, `order.py` (files for the page), then `tools/model.py` (the download) and `tools/web.py` (the packed files for the web)

`mend.py` and `hubfit5.py` need the published photo [heic0515a](https://esahubble.org/images/heic0515a/) as `sent.webp`. The rest are checks: `earth.py`, `truth.py`, `sync.py`, `compare.py`, `dustchk.py`, `chim4.py` to `chim6.py`. `tests/` drives the page with real mouse and keyboard events.

## Licence and credit

Code: MIT. The model: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), credit "Leon Hesthaug, space.leonhesthaug.com".

- Hubble: NASA, ESA and STScI, from the MAST archive. Programme 17500 is described in [Blair et al. 2026](https://arxiv.org/abs/2512.11103). Two small gaps are filled from the photo by NASA, ESA, J. Hester and A. Loll (Arizona State University).
- Based on observations obtained at the Canada-France-Hawaii Telescope (CFHT), which is operated by the National Research Council of Canada, the Institut National des Sciences de l'Univers of the Centre National de la Recherche Scientifique of France, and the University of Hawaii. Principal investigator of both programmes: Danny Milisavljevic.
- This research used the facilities of the Canadian Astronomy Data Centre operated by the National Research Council of Canada with the support of the Canadian Space Agency.
- This work has made use of data from the European Space Agency (ESA) mission [Gaia](https://www.cosmos.esa.int/gaia), processed by the Gaia Data Processing and Analysis Consortium ([DPAC](https://www.cosmos.esa.int/web/gaia/dpac/consortium)).
- The age of the chimney: [Rudie, Fesen and Yamada 2008](https://arxiv.org/abs/0801.0893).
