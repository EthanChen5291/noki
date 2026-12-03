**A rhythm game for typing practice!**

<table>
  <tr>
    <td width="50%"><img src="docs/media/gameplay.png" alt="Noki in play: words falling on the beat"></td>
    <td width="50%"><img src="docs/media/song-select.png" alt="The song select: Upload a file, and the Canon and Custom lists"></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/media/noki.png" alt="Noki"></td>
    <td width="50%"><img src="docs/media/intro-cats.png" alt="The intro's last shot: four cats holding up N, O, K and I, each lit"></td>
  </tr>
</table>

## How it works

Noki listens to a song and writes the level for it. The analysis in `analysis/` finds the tempo, the downbeat, and where the song builds and drops; `charting/` places words on those beats, at four difficulties (journey, classic, master, demon) and two modes (whole words, or single letters). Type each word as it lands on the beat. Import any song of your own from the song select and Noki charts it on the spot.

## Run it

```sh
pip install -r requirements.txt   # tested on Python 3.13
python3 main.py
```

```sh
python3 -m pytest                 # tests
```

A browser port lives in `web/` (Pixi.js + TypeScript); its plan and status are in [web/PORT.md](web/PORT.md).

## Credits

The soundtrack, art and animation are mine, except "Fluffing a Duck" by Kevin MacLeod ([incompetech.com](https://incompetech.com)), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## License

The code is [MIT](LICENSE). The music, art and animation are not covered by that license and may not be reused without permission.
