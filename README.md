# enclosure-lidar-detector

Finds earthwork enclosures in airborne LiDAR: ground closed by a rampart or a ditch, in the registers as ringforts, hillforts,
promontory forts, strongholds or ring ditches. Each place it finds comes with a view in 3D, a profile of the ground, its size
and coordinates, and the registered site it belongs to, if there is one. It learned from only 363 enclosures, none of them in Romania.

**[Mound and enclosure scanner](https://obuobuhub.github.io/mound-enclosure-scanner/):** finds burial mounds and enclosures together, in your browser, on a computer, a tablet or a phone.

## [Open the scanner](https://obuobuhub.github.io/enclosure-lidar-detector/)

It runs in your browser, on a computer or a tablet, with nothing to install: choose a place anywhere in Romania and scan a square or
a whole commune. What was found is shown on the relief, beside a satellite picture or the military map of 1916–1959. *Download* gives
an Excel table, points for Google Earth and GPS, GeoJSON for GIS, and the page itself, which opens anywhere.

*Scan my own terrain model* takes a GeoTIFF or an ASCII grid from any country, in any coordinate system, with cells of 5 m or
finer.

![An enclosure opened in the scanner](assets/figs/scanner.jpg)

## What it looks for

![Circular, semicircular and promontory enclosures](assets/figs/fig1_shapes.jpg)

Three shapes, by the line of the rampart (Olczak and Siuchniński 1976): circular, a closed line; semicircular, a line whose two ends
rest on a scarp or on water; promontory, a line across the neck of a spur. Ring ditches are searched for separately.

A signal is *strong* if ground without known sites gives at most one like it per 10 km², *medium* at one per 3 km² and *weak* at
one per km². That ground lies in Romania or, for your own terrain model, in Wales and Brandenburg. A signal is a place to check,
not a site: only fieldwork confirms an enclosure. Burial mounds with a hollow top, natural rises in a flood plain and bends of a
drain are signalled at times; enclosures with no measurable relief left are missed as a rule.

How it was trained and tested: [*Detecting earthwork enclosures in LiDAR with few training examples*](study/enclosures_LiDAR_few_training_examples.pdf) (PDF, 16 pages).

## On your computer

```
pip install -r requirements.txt
python -m scanner
```

opens the scanner in your browser. Scans are kept in `~/enclosure-scans`; terrain is downloaded as needed. It also runs
[in Google Colab](https://colab.research.google.com/github/ObuObuHub/enclosure-lidar-detector/blob/main/demo.ipynb).

## Data and credits

- **Terrain:** *LAKI III* airborne LiDAR, © ANCPI, for the counties of Dolj, Gorj, Mehedinți and Caraș-Severin, from
  [`tumulus-lidar-tiles`](https://github.com/ObuObuHub/tumulus-lidar-tiles); in the browser, averaged to cells of 2 m. For the rest of Romania, *RO-LiDAR
  GeoQuickView*, A. Hegyi ([arXiv:2606.08876](https://arxiv.org/abs/2606.08876)), data © ANCPI, read from its web maps as needed;
  the broad shape of the land from [Terrain Tiles](https://registry.opendata.aws/terrain-tiles/) (Mapzen), produced using
  Copernicus data and information funded by the European Union (EU-DEM), and SRTM, courtesy of the U.S. Geological Survey.
- **Enclosures and terrain used in training:** listed in [DATA.md](DATA.md).
- **In the scanner:** satellite pictures, powered by [Esri](https://www.esri.com); military maps 1:20,000 (*Planuri Directoare
  de Tragere*, 1916–1959) from [geo-spatial.org](https://www.geo-spatial.org/vechi/articole/eHarta), eHarta, CC BY-SA; registered sites from RAN, National
  Institute of Heritage; borders of communes © ANCPI, CC BY 4.0; base map and place search © OpenStreetMap contributors;
  maps drawn with [Leaflet](https://leafletjs.com).
- Author: **Chiper-Leferman Andrei** (ObuObuHub).

## Cite

Chiper-Leferman, A. (2026). *Detecting earthwork enclosures in LiDAR with few training examples*.
https://github.com/ObuObuHub/enclosure-lidar-detector

## License

Code: **MIT** ([LICENSE](LICENSE)). Model weights, docs and figures: **CC-BY-4.0**, with attribution to
Chiper-Leferman Andrei.
