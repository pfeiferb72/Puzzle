# Netz für den Umriss

`engine/src/main/resources/.../umriss.onnx` zeichnet den Umriss des Teils in der Mitte eines Ausschnitts nach und zeigt, wo überhaupt Teile liegen (`OutlineNet`). Trainiert ist es nur mit künstlichen Teilen: Jede Seite hat eine Nase oder ein Loch, am Rand des Puzzles ist sie gerade. Die Motive stammen aus dem freien Datensatz [Imagenette](https://github.com/fastai/imagenette). Echte Fotos des Puzzles sind nicht im Training und nicht im Repository.

```
pip install torch numpy opencv-python-headless onnx
python trainieren.py <Ordner mit Bildern> 30000 30          # Anzahl der Übungsbilder, Minuten
python trainieren.py <Ordner mit Bildern> 30000 20 net.pt   # weiter ab einem früheren Stand
```

- `teile.py` erzeugt die Fotos: Tisch, Schatten, Licht, Unschärfe, Rauschen und Nachbarteile wechseln zufällig. In einem Teil der Bilder ist die Mitte leer.
- `netz.py` beschreibt das Netz (rund 390.000 Gewichte).
- `trainieren.py` trainiert und schreibt `net.pt` und `umriss.onnx`.

Das mitgelieferte Netz entstand in drei Runden von zusammen rund einer Stunde auf 4 Prozessorkernen. Die Übungsbilder wurden dabei schrittweise schwerer: zuerst nur ganze Teile, dann holzfarbene Motive, harte Schatten und enge Nachbarn, zuletzt auch leere Stellen.
