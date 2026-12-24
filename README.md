Primäres Ziel dieses Projekts ist es, mehr über die Entwicklung eines neuronalen Netzes zu lernen. 
Dieser Prototyp wurde mit PyTorch implementiert und anhand des in PyTorch enthaltenen MNIST-Datensatzes trainiert.

„model.pth“ enthält bereits trainierte Modellparameter.
Beim Start des Programms kann in der Konsole ausgewählt werden, ob ein bestehendes Modell geladen oder ein neues Modell trainiert werden soll.

Nachdem ein Modell geladen wurde, kann in dem sich öffnenden Fenster mit gedrückter linker Maustaste eine Zahl gezeichnet werden.
Durch Drücken auf „Senden“ wird das 28 mal 28 Pixel große Graustufenbild sowohl in dem neu angelegten Ordner „images“ gespeichert
als auch an das neuronale Netz übermittelt. Dieses gibt seine Vorhersage in der Konsole hinter „Predicted Class:“ aus.

Das neuronale Netz gibt für jede Klasse (0–9) durch die log_softmax Funktion eine logarithmierte Wahrscheinlichkeit an.
Dies ist erforderlich, da die verwendete Loss-Funktion NLLLoss bereits logarithmierte Wahrscheinlichkeiten erwartet.
Um die tatsächlichen Wahrscheinlichkeiten zu erhalten, muss auf die Ausgaben des neuronalen Netzes die e-Funktion angewendet werden.

Interface (main.py) entwickelt von https://github.com/JustusTr

Neuronales Netz (neuronales_netz.py) entwickelt von https://github.com/HannoSte
