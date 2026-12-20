# Puzzle

Android-App (Java), die zeigt, wo ein Puzzleteil hingehört.

1. **Puzzlebild laden**: aus der Galerie oder den Karton fotografieren, Ecken zurechtziehen, Teilezahl angeben.
2. **Teil fotografieren**: einzeln, von oben, auf einfarbigem Untergrund.
3. Die App markiert den Platz, nennt Reihe und Spalte und sagt, wie weit du das Teil drehen musst.
4. Optional **Stand fotografieren**: Dann erscheint der Platz auch im Foto deines halb fertigen Puzzles, und die App sucht zuerst in den Lücken.

Alles läuft auf dem Handy. Die App braucht kein Internet und keine Berechtigungen.

## Installieren

Unter **Actions** den neuesten grünen Lauf öffnen und unten bei *Artifacts* `Puzzle.apk` laden (dafür bei GitHub anmelden). Android fragt beim Öffnen einmal, ob Apps aus dieser Quelle erlaubt sind. Voraussetzung: Android 8 oder neuer.

Selbst bauen: Ordner in Android Studio öffnen oder `./gradlew :app:assembleDebug`.

## Wie gut ist die Erkennung?

Gemessen an **simulierten** Teilefotos (Drehung, Schräglage, Schatten, Farbstich, Unschärfe, Rauschen), nicht an echten:

| Puzzle | Platz 1 richtig | unter den ersten 3 |
|---|---|---|
| 500 Teile, 7 Bilder, 140 Teile | 79 % | 82 % |
| 1000 Teile, 9 Bilder, 180 Teile | 67 % | 74 % |

Detailreiche Motive liegen deutlich höher, einfarbige Flächen (Himmel, schwarzer Hintergrund) deutlich niedriger: Dort sehen viele Plätze gleich aus. Die App sagt deshalb dazu, wie sicher sie ist. Steht dort „Hier gehört es hin“, stimmte das bei 187 von 190 Teilen. Diese Schätzung wurde allerdings an denselben 320 Teilen angepasst, und ein Teil der Bilder diente auch zum Abstimmen der Suche.

## Aufbau

| Ordner | Inhalt |
|---|---|
| `engine` | Bilderkennung in reinem Java mit OpenCV, ohne Android |
| `engine/src/shared` | Simulierte Puzzles für die Tests |
| `app` | Oberfläche |

So sucht die App:

- `PieceSegmenter` lernt die Farben des Untergrunds am Bildrand und stellt das Teil mit GrabCut frei.
- `PieceLocator` kennt aus Teilezahl und Bildgröße die Größe eines Teils. Es probiert grob jede Lage in 24 Drehungen und 3 Größen und rechnet die besten Treffer in höherer Auflösung nach (`Refiner`). Verglichen werden Struktur, Kontrast und mittlere Farbe.
- `ProgressAnalyzer` richtet das Foto des Stands mit SIFT-Merkmalen und einer Homographie an der Vorlage aus und erkennt belegte Stellen.

## Tests

`./gradlew :engine:test` prüft die Erkennung auf dem PC. GitHub Actions baut bei jedem Push die App und spielt den Ablauf auf Emulatoren mit Android 8 und 15 durch; die Bildschirmfotos hängen am Lauf.

Eigene Messung: `Benchmark` in `engine/src/test` mit beliebigen Bildern starten.

`app/debug.keystore` ist ein öffentlicher Test-Schlüssel, damit sich neue Builds über alte installieren lassen. Für den Play Store braucht es einen eigenen, geheimen Schlüssel.
