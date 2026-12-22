# Puzzle

Android-App (Java), die zeigt, wo ein Puzzleteil hingehört.

1. **Puzzlebild laden**: aus der Galerie oder den Karton fotografieren, Ecken zurechtziehen, Teilezahl angeben.
2. **Teil fotografieren**: einzeln, von oben, auf einfarbigem Untergrund.
3. Die App markiert den Platz, nennt Reihe und Spalte und sagt, ob du das Teil um eine Viertel- oder halbe Drehung wenden musst. Rand- und Eckteile erkennt sie an den geraden Seiten und sucht sie nur am passenden Rand.
4. Optional **Stand fotografieren**: Dann erscheint der Platz auch im Foto deines halb fertigen Puzzles, und die App sucht zuerst in den Lücken.

Alles läuft auf dem Handy. Die App braucht kein Internet und keine Berechtigungen.

## Installieren

Unter **Actions** den neuesten grünen Lauf öffnen und unten bei *Artifacts* `Puzzle.apk` laden (dafür bei GitHub anmelden). Android fragt beim Öffnen einmal, ob Apps aus dieser Quelle erlaubt sind. Voraussetzung: Android 8 oder neuer.

Selbst bauen: Ordner in Android Studio öffnen oder `./gradlew :app:assembleDebug`.

## Wie gut ist die Erkennung?

Gemessen an **simulierten** Teilefotos (Drehung, Schräglage, Schatten, Farbstich, Unschärfe, Rauschen), nicht an echten:

| Puzzle | Platz 1 richtig | unter den ersten 3 |
|---|---|---|
| 500 Teile, 7 Bilder, 140 Teile | 81 % | 85 % |
| 1000 Teile, 9 Bilder, 180 Teile | 76 % | 79 % |
| 1000 Teile, nur Rand- und Eckteile, 108 Teile | 76 % | 82 % |

Ob ein Teil Innen-, Rand- oder Eckteil ist, stimmte bei 417 von 428 Teilen. Die Fehler kamen fast alle daher, dass die Freistellung auf ähnlich gefärbtem Holz ein Stück des Teils abschnitt.

Detailreiche Motive liegen deutlich höher, einfarbige Flächen (Himmel, schwarzer Hintergrund) deutlich niedriger: Dort sehen viele Plätze gleich aus. Die App sagt deshalb dazu, wie sicher sie ist. Steht dort „Hier gehört es hin“, stimmte das bei 272 von 274 Teilen. Diese Schätzung wurde allerdings an denselben 428 Teilen angepasst, und ein Teil der Bilder diente auch zum Abstimmen der Suche.

## Aufbau

| Ordner | Inhalt |
|---|---|
| `engine` | Bilderkennung in reinem Java mit OpenCV, ohne Android |
| `engine/src/shared` | Simulierte Puzzles für die Tests |
| `app` | Oberfläche |

So sucht die App:

- `PieceSegmenter` lernt die Farben des Untergrunds am Bildrand und stellt das Teil mit GrabCut frei.
- `PieceShape` liest aus dem Umriss die Achsen des Teils und seine geraden Seiten. Ein Teil wird nur so eingebaut, dass seine Kanten parallel zum Bildrand liegen; es gibt also genau vier Drehungen.
- `PieceLocator` kennt aus Teilezahl und Bildgröße die Größe eines Teils. Es probiert grob jede Lage in diesen vier Drehungen und 3 Größen. Eine gerade Seite muss am passenden Rand liegen, eine Seite mit Nase oder Loch nicht am Rand (`BorderRule`). Die besten Treffer rechnet es in höherer Auflösung nach (`Refiner`). Verglichen werden Struktur, Kontrast und mittlere Farbe.
- `ProgressAnalyzer` richtet das Foto des Stands mit SIFT-Merkmalen und einer Homographie an der Vorlage aus und erkennt belegte Stellen.

## Tests

`./gradlew :engine:test` prüft die Erkennung auf dem PC. GitHub Actions baut bei jedem Push die App und spielt den Ablauf auf Emulatoren mit Android 8 und 15 durch; die Bildschirmfotos hängen am Lauf.

Eigene Messung: `Benchmark` in `engine/src/test` mit beliebigen Bildern starten.

`app/debug.keystore` ist ein öffentlicher Test-Schlüssel, damit sich neue Builds über alte installieren lassen. Für den Play Store braucht es einen eigenen, geheimen Schlüssel.
