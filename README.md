# Puzzle

Android-App (Java), die zeigt, wo ein Puzzleteil hingehört.

1. **Puzzlebild laden**: aus der Galerie oder den Karton fotografieren, Ecken zurechtziehen, Teilezahl angeben.
2. **Teile fotografieren**: von oben, auf einfarbigem Untergrund. Liegen mehrere Teile im Bild, umrandet die App sie, und du tippst eines an. Danach kannst du über „Teil im Foto wählen“ aus demselben Foto das nächste nehmen. Das klappt auch mit dem Foto vom Stand, wenn darauf lose Teile liegen.
3. Die App markiert den Platz, nennt Reihe und Spalte und sagt, ob du das Teil um eine Viertel- oder halbe Drehung wenden musst. Rand- und Eckteile erkennt sie an den geraden Seiten und sucht sie nur am passenden Rand.
4. Optional **Stand fotografieren**: Dann erscheint der Platz auch im Foto deines halb fertigen Puzzles, die App schließt belegte Flächen aus und vergleicht Nasen und Löcher des Teils mit den Lücken. Je mehr Nachbarteile schon liegen, desto mehr bringt das.

Alles läuft auf dem Handy. Die App braucht kein Internet und keine Berechtigungen.

## Installieren

Unter **Actions** den neuesten grünen Lauf öffnen und unten bei *Artifacts* `Puzzle.apk` laden (dafür bei GitHub anmelden). Android fragt beim Öffnen einmal, ob Apps aus dieser Quelle erlaubt sind. Voraussetzung: Android 8 oder neuer.

Selbst bauen: Ordner in Android Studio öffnen oder `./gradlew :app:assembleDebug`.

## Wie gut ist die Erkennung?

Gemessen an **simulierten** Teilefotos (Drehung, Schräglage, Schatten, Farbstich, Unschärfe, Rauschen), nicht an echten:

| Puzzle | Stand | ohne Foto des Stands | mit Foto |
|---|---|---|---|
| 1000 Teile | 40 % gelegt | 72 % | 72 % |
| 1000 Teile | 75 % gelegt | 88 % | 86 % |
| 1000 Teile | 95 % gelegt | 75 % | 90 % |
| 500 Teile | 40 % gelegt | 74 % | 75 % |
| 500 Teile | 75 % gelegt | 65 % | 76 % |
| 500 Teile | 95 % gelegt | 88 % | 88 % |

Angegeben ist, wie oft der erste Vorschlag stimmte; je Zeile rund 72 Teile aus 12 Bildern. Einzelne Zeilen schwanken deshalb um etwa ±10 Punkte. Insgesamt stieg die Quote mit Foto gegenüber der vorigen Fassung bei 1000 Teilen von 73 auf 83 % und bei 500 Teilen von 69 auf 80 %.

Einfarbige Flächen (Himmel, schwarzer Hintergrund) bleiben schwierig, solange rundum noch nichts liegt: Dort sehen viele Plätze gleich aus. Die App sagt deshalb dazu, wie sicher sie ist. Stand mit Foto „Hier gehört es hin“, stimmte das bei 299 von 304 Teilen. Die Schätzung wurde an der Hälfte dieser Teile angepasst.

Ein erster Versuch mit **echten** Fotos (500 Teile, 6 Teile auf einem Holztisch bei Lampenlicht, Vorlage war ein Foto des fertigen Puzzles): 5 von 6 Teilen richtig an erster Stelle. Beim sechsten, fast einfarbigen Teil meldete die App „Nicht eindeutig“. An diesen Fotos wurde die Erkennung auch abgestimmt.

Schwerer ist ein Foto mit vielen losen Teilen eines 2000er-Puzzles (Collage, Vorlage vom Karton fotografiert). Von 16 Teilen, jeweils samt Nachbarn ausgeschnitten, landen sieben mit klarem Motiv dem Augenschein nach am richtigen Platz. Bei Teilen, die fast nur Himmel zeigen, ist der Platz meist falsch, einmal sogar mit hoher Sicherheit.

Den **Umriss** zeichnet ein kleines neuronales Netz nach. Gemessen an 220 künstlichen Teilen auf Fotos echter Holztische stimmt der angezeigte Umriss bei 95 % (überall auf 6 % der Teilseite genau), vorher bei 10 %. Auf einem echten Foto des ganzen Tischs umrandet die App jetzt alle 14 einzeln liegenden Teile. Bei Teilen, die sich berühren oder harte Schatten werfen, bleibt der Umriss ungenauer.

## Aufbau

| Ordner | Inhalt |
|---|---|
| `engine` | Bilderkennung in reinem Java mit OpenCV, ohne Android |
| `engine/src/shared` | Simulierte Puzzles für die Tests |
| `app` | Oberfläche |
| `training` | Damit ist das Netz für den Umriss trainiert |

So sucht die App:

- `PieceSegmenter` lernt die Farben des Untergrunds am Bildrand und stellt das Teil mit GrabCut frei.
- Danach schneidet er Schatten ab, die neben dunklen Teilen gern mit ausgeschnitten werden. Weil Schatten auf Holz und braune Muster gleich aussehen, schneidet er verschieden streng und nimmt den Umriss mit den geradesten Seiten.
- `PieceIsolator` hilft, wenn mehrere Teile im Foto liegen: Es probiert jede häufige Farbe als Untergrund, trennt sich berührende Teile und behält das mittlere.
- `PhotoPieces` sucht alle Teile in einem Foto, damit man in der App eines antippen kann. Übersehene Teile lassen sich trotzdem antippen, dann schneidet es rund um diese Stelle aus. Es sucht auf zwei Wegen: nach Farbe, das trennt auch sich berührende Teile, und nach Flächen, die ringsum eine Kante haben oder anders gefärbt sind als der Tisch daneben. So bleiben Teile ganz, die stellenweise wie Holz aussehen.
- `OutlineNet` zeichnet danach jeden Umriss mit einem kleinen neuronalen Netz nach. Farben und Kanten allein folgen oft dem Motiv oder der Maserung; das Netz hat gelernt, dass jede Seite eine Nase, ein Loch oder am Rand eine gerade Kante hat. Trainiert ist es nur mit künstlichen Teilen (Ordner `training`). Sind einige Teile bekannt, sucht es das Foto auch nach übersehenen ab. Wo es unsicher ist, gilt der Umriss aus Farben und Kanten.
- `PieceShape` liest aus dem Umriss die Achsen des Teils und seine geraden Seiten. Ein Teil wird nur so eingebaut, dass seine Kanten parallel zum Bildrand liegen; es gibt also genau vier Drehungen.
- `PieceLocator` kennt aus Teilezahl und Bildgröße die Größe eines Teils. Es probiert grob jede Lage in diesen vier Drehungen und 3 Größen rund um die, bei der das Viereck des Teils eine Zelle füllt. Eine gerade Seite muss am passenden Rand liegen, eine Seite mit Nase oder Loch nicht am Rand (`BorderRule`). Die besten Treffer rechnet es in höherer Auflösung nach (`Refiner`). Verglichen werden Struktur, Kontrast und mittlere Farbe.
- `Slope` gleicht Licht von der Seite aus, das einfarbige Teile an einem Ende heller macht.
- `ProgressAnalyzer` richtet das Foto des Stands mit SIFT-Merkmalen und einer Homographie an der Vorlage aus.
- `GapMap` entscheidet für jeden Punkt dieses Fotos, ob dort ein Teil liegt oder der Tisch zu sehen ist. Lose Gruppen im Rahmen, die nicht zur Vorlage darunter passen, zählen weder als belegt noch als frei.
- `GapFit` legt den Umriss des Teils in die Lücken: Innen muss Tisch sein, außen je Seite ein Nachbarteil oder nichts. Das liefert zusätzliche Kandidaten und Punkte.

## Tests

`./gradlew :engine:test` prüft die Erkennung auf dem PC. GitHub Actions baut bei jedem Push die App und spielt den Ablauf auf Emulatoren mit Android 8 und 15 durch; die Bildschirmfotos hängen am Lauf.

Eigene Messung: `Benchmark` (einzelne Teile) oder `ProgressBenchmark` (mit Foto des Stands) in `engine/src/test` mit beliebigen Bildern starten.

`app/debug.keystore` ist ein öffentlicher Test-Schlüssel, damit sich neue Builds über alte installieren lassen. Für den Play Store braucht es einen eigenen, geheimen Schlüssel.
