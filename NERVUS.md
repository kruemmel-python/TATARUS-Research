# TATARUS NERVUS im C++20-SDK

Jede Instanz von `SyntheticOrganism` besitzt eigene Leitungsbahnen, einen Hirnstamm-Regelkreis und einen spinalen Reflexbogen. Alle vier Schrittvarianten nutzen denselben Organismus-Kern. Herz, Gefäßregulation und Lunge verwenden beim nächsten Körperschritt den zuletzt angekommenen efferenten Antrieb. Die bisherige Baroreflexgleichung läuft als messbare Referenz mit.

## Signalwege

| Eingang | Verarbeitung | Wirkung |
| --- | --- | --- |
| Karotissinus (IX), Aortenbogen (X) | NTS → CVLM → RVLM → sympathische prä- und postganglionäre Bahn | Sympathikustonus für Herz und Kreislauf |
| NTS-Drucksignal und Chemosensorik | Nucleus ambiguus und vereinfachter dorsaler Vaguskern → präganglionärer Vagus → kardiales Ganglion → kurze C-Bahn | Parasympathischer Herzantrieb |
| Vorhofdruck | Eigener lokaler kardialer Zustand | Modulation des kardialen Ganglions |
| Blutgase, Lungendehnung | Chemorezeptorafferenz, pulmonaler Vagus, NTS und Atemrhythmusgenerator | Phrenischer Antrieb moduliert die vorhandene Lungenmechanik |
| Gelenkdrehmoment | Propriozeptive Afferenz → spinaler Motorausgang → verzögerte motorische Leitung | Reflexaktivität im sensorischen Kontext und in der Telemetrie |
| Blutgase, Glukose, Kalium | Lokale Versorgung und langsamer hypothalamischer Zustand | Leitungsqualität, Reparatur und langsamer adrenerger Beitrag |

## Zeit und Modellauflösung

Die Leitungsuhr arbeitet in 5-ms-Schritten. Zwischen zwei Aufrufen bleibt der Zeitrest erhalten. Rezeptorwerte werden über den jeweiligen Aufruf konstant gehalten. Bei großen Körperschritten ist die zeitliche Auflösung der geschlossenen Organrückkopplung entsprechend gröber. Die Ereignisse kodieren die rekrutierte Aktivität einer Faserpopulation. Die Laufzeit ergibt sich aus Länge durch Geschwindigkeit plus einer modellierten synaptischen Millisekunde, aufgerundet auf einen Leitungsschritt. Fallen zwei Populationsmeldungen derselben Bahn auf denselben Ankunftsschritt, gilt der jüngere Wert.

Gewebe und Peripherie nutzen dieselbe Myelin-/Kaliberfunktion und dieselbe Berechnung des Ankunftsfachs. Die beiden Systeme behalten ihre jeweiligen Zeitskalen und Geschwindigkeitseinheiten. Der Parameter Myelin-Integrität bezeichnet bei C-Fasern keinen Isolationsgewinn. Schädigung und metabolische Versorgung wirken dort weiterhin auf die Übertragung.

Für eine auswählbare Bahn kann eine repräsentative Faser mit sechs gekoppelten Membrankompartimenten mitlaufen. Gates für Natrium und Kalium sowie eine Leckleitfähigkeit bestimmen das Potential. Der Integrationsschritt beträgt 0,025 ms. Ein distaler Schwellenübertritt gibt ein Ereignis für den anschließenden makroskopischen Transport frei. Die sechs Abschnitte bilden einen lokalen Ausschnitt ab. Bahnlängen, Modellverstärkungen und Reparaturzeiten sind Forschungsparameter. Der spinale Ausgang beschreibt einen Reflexantrieb. Die Spielwelt enthält kein mechanisches Muskelmodell dieses Reflexes.

## SDK-Zugriff

```cpp
#include "tatarus/organism.hpp"

void vagusExperiment(tatarus::organism::SyntheticOrganism& body) {
    using tatarus::nervus::Path;
    auto& nerves = body.nervusSystem();

    nerves.selectDetailedPath(Path::aorticX);
    nerves.setIntegrity(Path::aorticX, 0.9, 0.4);
    body.step({}, {}, 0.05);

    nerves.setBlocked(Path::cardiacVagusB, true);
    body.step({}, {}, 0.05);
    nerves.setBlocked(Path::cardiacVagusB, false);
    nerves.selectDetailedPath(Path::count); // zurück zum Populationsmodell
}
```

`fiber(path)` liefert Integrität, Versorgung, Geschwindigkeit, zuletzt angekommene Aktivität und Ereigniszähler. `cable().segments()` stellt die sechs Membranpotentiale und Gates bereit. `telemetry().nervus` enthält die Schaltkreiszustände. Die C-Abfrage `tatarus_organism_get_json` liefert diese zusammen mit den Leitungsdaten. Die native Live-Bridge meldet NTS, RVLM, kardiales Ganglion und Atemantrieb je Organismus.

Der Verzeichnis-Snapshot sichert die vollständige bestehende Körper-/Mind-Simulation sowie Restzeit, laufende Ereignisse, Blockaden und Kanalzustände von NERVUS. Das SDK liest alte Körper-Snapshots und initialisiert dann die neuen Bahnen im Startzustand. Die bestehende kompakte C-Textschnittstelle erhält ebenfalls den NERVUS-Zustand. Ihre übrigen Körperfelder folgen der bisherigen Teilzustandssemantik.

## Bauen und prüfen unter Windows

Im entpackten SDK-Stamm mit Visual Studio 2022 und CMake:

```powershell
cmake -S . -B build-nervus -G "Visual Studio 17 2022" -A x64 -DTATARUS_BUILD_TESTS=ON
cmake --build build-nervus --config Release --parallel 4
ctest --test-dir build-nervus -C Release -R tatarus_nervus_tests --output-on-failure
```

Die mitgelieferte Developer-Ausgabe enthält den neuen NERVUS-Test. Die ursprüngliche SDK-Testsammlung war im Ausgangsarchiv nicht enthalten. Die Messwerte im Test entstehen aus kontrollierten Simulationseingaben. Eine physiologische Kalibrierung anhand externer Messreihen steht aus.
