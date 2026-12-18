# Logbuch

## 16.12.2026: Daten und Setup

**Entscheidungen**
- Motiv: Stil von Claude Monet. 33 Gemälde aus der API des Art Institute of Chicago, dort als gemeinfrei (CC0) markiert. Quellen in `data/sources.csv`.
- Aufteilung: 25 Training, 5 Validierung, 3 ausgeschlossen (sonst wären 6 von 33 Bildern Heuhaufen). Ähnliche Bildpaare liegen nie auf beiden Seiten.
- Captions nennen weder Monet noch Impressionismus, damit der Stil am Trigger `clmnt style` hängt. Sichtbare Signaturen sind beschrieben.
- Modell: `FLUX.2-klein-base-4B` (nicht destilliert), für Baseline und LoRA identisch.
- Baseline in drei Varianten (neutral, impressionistisch, "Claude Monet"), weil das Basismodell Monet vermutlich schon kennt.

**Fehlversuche**
- PyTorch ließ sich nicht installieren: Das System-Python war die Intel-Version. Lösung: eigenes Apple-Chip-Python im Projekt.
- Der Datenlader fand nur 1 von 25 Bildern. Die `datasets`-Bibliothek leitet Splits aus Dateinamen ab, und "normandy-train" enthält "train". Lösung: Trainingskopien heißen nur nach Museumsnummer.

**Offen**
- Testbild auf dem Mac, dann Entscheidung: Baseline lokal oder in der Cloud.
- Training selbst ist noch nicht auf einer GPU getestet.

## 17.12.2026: Testbild auf dem Mac

- Modell vollständig geladen (Download über Nacht, ca. 75 Minuten).
- Testbild abgebrochen: Der Prozess belegte 17,4 GB von 24 GB, macOS lagerte Speicher auf die Platte aus, nach 8 Minuten kein Fortschritt.
- Entscheidung: Baseline, Training und Auswertung laufen auf einer gemieteten GPU (RunPod, L40S 48 GB). Komprimierte Modellvarianten für den Mac verworfen, weil Vorher/Nachher dann nicht mehr mit demselben Modell verglichen würden.
- PyTorch 2.15 gibt es nur für CUDA 13.2+, also braucht der Pod Treiber 580 oder neuer. `pod_setup.sh` prüft das als Erstes.

## 17.12.2026: Pod und Baseline

- RunPod: L40S und A6000 nicht verfügbar, daher A40 48 GB in CA-MTL-1 ($0,59/h) mit 50-GB-Netzwerkvolume unter `/workspace`.
- Pod-Prüfung: Treiber 595, CUDA 13.2, torch 2.15.0+cu132. Upload und Setup ok, Modell in 14 s geladen.
- Fehler beim Upload: tar konnte auf dem Netzwerkvolume keine Besitzer setzen. Lösung: `--no-same-owner` in `pod_sync.sh`.
- Baseline: 129 Bilder in 1 h 43 min (45,9 s pro Bild, 20 GB GPU-Speicher), ca. 1,20 $. Liegen in `eval/baseline/`.
- Erster Eindruck: Auch mit "Claude Monet" im Prompt sind die Bilder gesättigt, scharfkantig und glatt, mit erfundener Signatur. Echte Monets sind gedämpft, dunstig, mit gebrochenem Pinselstrich. Viel Raum für die LoRA.
- Fehler im Mac-Watcher: `pgrep -f` über SSH fand seinen eigenen Befehl, daher meldete er ewig "läuft". Bilder manuell geholt. Merken: beim nächsten Watcher mit `pgrep -f "[s]cripts/generate.py"` prüfen.
- Pod um ca. 21:10 gestoppt. Nächster Schritt: Pod starten, `pod_run.sh train-smoke`, dann `train`.

## 18.12.2026: Training und Auswertung

- Alter Pod startete nicht (GPU auf dem Host vergeben). Neuer A40-Pod `izywlxxn05rdne` in CA-MTL-1 mit demselben Volume, alter Pod gelöscht. Merken: Ein gestoppter Pod hängt an seiner Maschine; nächstes Mal mit neuem Pod auf dem Volume rechnen.
- Zeitzone: Die Pod-Uhr geht eine Stunde nach. Zeiten ab jetzt in Mac-Zeit.
- Smoke-Test (20 Schritte): ok, 2,0 s pro Schritt, LoRA 33 MB, 120 Tensoren, 16,7 Mio. Zahlen (0,4 % des Bildmodells). LoRA sitzt in den Doppelblöcken nur auf der Bildseite.
- run-01 (rank 16, alpha 16, lr 1e-4 konstant, 1500 Schritte): 52 min, keine Fehler, 6 Checkpoints.
- Checkpoint-Vergleich: Stil bei normaler Stärke vorhanden, aber schwach, kaum Unterschied zwischen 250 und 1500 Schritten.
- Schnelltest mit Schritt 1500: Triggerwort ohne LoRA ändert nichts, alle Unterschiede kommen von der LoRA. Doppelte Stärke (2.0) deutlich näher an Monet. Farb- und Lichtwörter allein ergeben Pastell, aber keine Pinselstriche.
- Vermutung: Die Captions beschreiben Farben und Licht und binden diese Merkmale an normale Wörter statt an den Trigger. Möglicher run-02: Captions nur mit Inhalt.
- Finale Auswahl: Schritt 1500, LoRA-Stärke 2.0. 51 Nachher-Bilder in `eval/lora/` (53 s pro Bild).
- Ergebnis: Validierungsszenen (Parlament, Mohnfeld, Creuse) sehr nah am Original. Kosten von 2.0: Komposition kippt teils (Steg, doppelte Zitronenschale), Inhalt driftet. Kontrollen bleiben ohne Monet-Stil, aber der Inhalt verschiebt sich (Tasse ohne Henkel). Stärke 1.5 als Kompromiss denkbar.
- Bugfix `pod_run.sh`: Prüfung "läuft schon etwas?" zählt nur echte Python-Prozesse (vorher fand pgrep die eigene SSH-Zeile). Neu: `after STEP [STÄRKE]` und `generate.py --lora-scale`.
- LoRA-Dateien lokal in `runs/`, Prüfsumme von Schritt 1500 stimmt. Pod um ca. 19:05 gestoppt. Kosten heute ca. 1,65 $, Guthaben 11,98 $.
- Abends: Pod `izywlxxn05rdne` und Volume `qhlr9ghdgn` gelöscht. Auf dem RunPod-Konto läuft nichts mehr, Guthaben 11,96 $. Für einen weiteren Lauf: neues Volume und neuer Pod, dann `pod_sync.sh up` und `pod_setup.sh` (ca. 10 min).
