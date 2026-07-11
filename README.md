# **Tema 2 IA**

#### **Simion George Constantin – 333CB**

# **1. Introducere**

Tema reprezinta un pipeline complet de antrenare in PyTorch (Dataset, DataLoader, model, loss, optimizer, bucla train/eval, logare TensorBoard, salvare checkpoint per experiment) si rezolvarea a doua probleme de clasificare imagini cu 7 clase fiecare:

- **Vai de pielea mea**: 7 clase: akiec, bcc, bkl, df, mel, nv, vasc. Train: 6009, Test local: 2003, Kaggle: 2003.
- **You're on candid camera:** 7 clase: 1=Surprise, 2=Fear, 3=Disgust, 4=Happiness, 5=Sadness, 6=Anger, 7=Neutral. Train: 10434, Local test: 1837, Remote test: 3068.

Ambele seturi sunt puternic **dezechilibrate**. Pe skin clasa nv reprezinta ~67% din train (4023 / 6009), iar df doar ~1% (69 / 6009). Pe faces clasa Happiness reprezinta ~39% (4057 / 10434), iar Fear ~2% (239 / 10434). Din acest motiv metrica oficiala in Kaggle este F1-macro, nu accuracy.

Toate experimentele au folosit acelasi pipeline reutilizabil (functia «run\_experiment») cu logare TensorBoard, salvare automata a celui mai bun checkpoint (dupa F1-macro), si generare automata a matricelor de confuzie si curbelor train/val.

# **2. Preprocesare si augmentari**

#### **Resize:**

- 96x96 pentru MLP si CNN propriu (apropiat de rezolutia originala 130x100 / 100x100).
- 224x224 pentru ResNet18 finetuning, cerinta a arhitecturii pre-antrenate pe ImageNet.

#### **Normalizare:**

- Skin: mean=[0.7646, 0.5464, 0.5712], std=[0.1410, 0.1532, 0.1706] (valori date in enunt).
- Faces: incarcate din splits/norm\_stats.json (calculate pe train), cu fallback la ImageNet.
- ResNet18: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] (ImageNet, obligatoriu).

**Augmentari** (aplicate doar pe train, niciodata pe val/test):

- **Faces**: RandomHorizontalFlip, RandomRotation(15), RandomCrop, ColorJitter(0.2). Fara flip vertical pentru ca fetele au o orientare naturala si o intoarcere ar schimba semantica problemei.
- **Skin**: RandomHorizontalFlip + RandomVerticalFlip (leziunile nu au orientare naturala), RandomRotation(180), RandomCrop, ColorJitter(0.1) foarte subtil deoarece culoarea conteaza pentru diagnostic (melanom vs nev benign), deci jitter agresiv ar putea altera trasaturi relevante.

Cele patru variante folosite in ablatie sunt: none (doar resize + center crop), geo (doar transformari geometrice), color (doar ColorJitter), full (combinatia).

![](images/_page_1_Picture_0.jpeg)

Augmentarile pastreaza clasa initiala, dar introduc variatii utile de pozitie, rotatie, crop si culoare. Pentru skin, transformarile geometrice sunt mai libere deoarece leziunile nu au orientare naturala, iar pentru faces modificarile sunt mai moderate pentru a nu schimba expresia sau orientarea fetei.

## **3. Arhitectura MLP**

Structura folosita:

```
Flatten(3 x 96 x 96) -> Linear(in, 512) -> ReLU -> [Dropout(0.4)]
-> Linear(512, 256) -> ReLU -> [Dropout(0.4)]
-> Linear(256, 7)
```

MLP-ul ignora structura spatiala a imaginii si nu are inductive bias pentru locality / translation invariance. Este folosit ca **baseline** si se asteapta sa fie depasit de CNN.

**Ablatie cu / fara dropout** (15 epoci, Adam, lr=1e-3):

| Dataset | Experiment             | Best ep | Val acc | F1-macro | F1-micro |
|---------|------------------------|---------|---------|----------|----------|
| skin    | 01 MLP fara<br>dropout | 11      | 0.7064  | 0.3695   | 0.7064   |
| skin    | 02 MLP cu<br>dropout   | 10      | 0.6545  | 0.2355   | 0.6545   |
| faces   | 01 MLP fara<br>dropout | 10      | 0.5302  | 0.4149   | 0.5302   |
| faces   | 02 MLP cu<br>dropout   | 11      | 0.4692  | 0.3048   | 0.4692   |

Observam ca in setarea curenta (15 epoci, dropout 0.4) regularizarea s-a dovedit prea agresiva si a redus si accuratetea, si F1-macro pe ambele seturi. Probabil cu dropout mai mic (0.2) sau cu mai multe epoci modelul cu dropout ar fi generalizat mai bine. MLP-ul fara dropout invata mai usor structura, dar e clar limitat de absenta inductive bias-ului spatial.

![](images/_page_2_Figure_7.jpeg)

Pentru MLP pe skin, loss-ul de train scade constant, dar loss-ul de validare ramane instabil si nu urmeaza aceeasi tendinta. Diferenta dintre train si val arata ca modelul invata partial setul de train, dar generalizeaza limitat, ceea ce era de asteptat pentru un MLP pe imagini.

![](images/_page_3_Figure_0.jpeg)

![](images/_page_3_Figure_1.jpeg)

Pentru faces, acuratetea pe train creste constant, dar acuratetea pe validare ramane mult mai mica si oscilanta. Acest comportament indica overfitting si arata limita principala a MLP-ului: nu foloseste structura spatiala a fetei.

## **4. Arhitectura CNN**

Structura comuna utilizata pe ambele seturi:

- **4 straturi convolutionale** cu canale 32 -> 64 -> 128 -> 256.
- Primul kernel adaptat la set: **5x5 pentru skin** (trasaturi de scara mai mare cu asimetrie, contur pigmentar), **3x3 pentru faces** (trasaturi de scara mica cu ochi, gura, sprancene) iar straturile urmatoare folosesc 3x3.
- Pattern Conv2d -> [BatchNorm2d] -> ReLU (bias=False cand exista BN, pentru ca BN are propriul beta).
- MaxPool2d(2) intre primele 3 blocuri, **AdaptiveAvgPool2d(1)** dupa al patrulea bloc si **global average pooling**, care face reteaua agnostica fata de dimensiunea exacta a intrarii si reduce overfit-ul.
- Classifier cu **2 straturi liniare**: Linear(256, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 7).

Urmatoarele restrictii au forst urmate: **maxim 4 straturi convolutionale, maxim 2 straturi liniare, global average pooling**.

**Ablatie BatchNorm** (15 epoci, fara augmentari):

| Dataset | Experiment     | Best ep | Val acc | F1-macro | F1-micro |
|---------|----------------|---------|---------|----------|----------|
| skin    | 03 CNN fara BN | 14      | 0.7319  | 0.4000   | 0.7319   |
| skin    | 04 CNN cu BN   | 10      | 0.7299  | 0.4298   | 0.7299   |
| faces   | 03 CNN fara BN | 15      | 0.5694  | 0.3917   | 0.5694   |
| faces   | 04 CNN cu BN   | 15      | 0.6113  | 0.4804   | 0.6113   |

Vedem cum BatchNorm aduce un castig clar pe faces (+0.04 acc, +0.09 F1-macro) si imbunatateste F1-macro pe skin la o epoca timpurie (convergenta mai rapida). Asa cum se astepta, BN stabilizeaza antrenarea, reduce zgomotul gradientilor si permite invatare mai eficienta.

![](images/_page_4_Figure_11.jpeg)

Curbele pentru CNN cu BatchNorm pe skin sunt mai stabile decat la MLP, iar loss-ul de validare scade pana in jurul epocii celei mai bune. Acuratetea de validare urca rapid si apoi se stabilizeaza, ceea ce sugereaza o convergenta buna pentru arhitectura CNN.

![](images/_page_5_Figure_0.jpeg)

Matricea de confuzie arata o imbunatatire fata de MLP, dar modelul inca favorizeaza clasa nv, cea mai frecventa din set. Clasele bcc, bkl, mel si vasc sunt identificate mai bine, insa df ramane dificila din cauza numarului foarte mic de exemple.

![](images/_page_5_Figure_2.jpeg)

Pe faces, CNN cu BatchNorm are o crestere clara a acuratetii de validare, iar train accuracy continua sa creasca pe parcursul epocilor. Diferenta dintre train si val sugereaza un inceput de overfitting, dar rezultatul este mult mai bun decat la MLP.

![](images/_page_6_Figure_0.jpeg)

Modelul recunoaste bine clasele dominante, in special Happiness si Neutral, dar are dificultati pe clasele rare precum Fear si Disgust. Acest lucru explica de ce accuracy este relativ buna, dar F1-macro ramane limitat de performanta pe clasele minoritare.

# **5. Ablatie augmentari**

Patru variante de augmentari pe CNN cu BN, 15 epoci fiecare:

| Dataset | Augmentari | Val acc | F1-macro | F1-micro |
|---------|------------|---------|----------|----------|
| skin    | 05 none    | 0.7224  | 0.4252   | 0.7224   |
| skin    | 06 geo     | 0.7244  | 0.4043   | 0.7244   |
| skin    | 07 color   | 0.7349  | 0.4232   | 0.7349   |
| skin    | 08 full    | 0.7274  | 0.3981   | 0.7274   |
| faces   | 05 none    | 0.5433  | 0.4474   | 0.5433   |
| faces   | 06 geo     | 0.5917  | 0.4186   | 0.5917   |
| faces   | 07 color   | 0.5972  | 0.4354   | 0.5972   |
| faces   | 08 full    | 0.6113  | 0.4122   | 0.6113   |

**Observam ca** pe accuratete, augmentarile (in special full pe faces) ajuta vizibil. Pe F1-macro insa, varianta none iese cel mai bine pentru ambele seturi. Explicatia este ca, in absenta augmentarilor, modelul tinde sa supra-invete clasele dominante (acc creste), iar augmentarile combinate cu dezechilibrul fac modelul sa fluctueze pe clasele rare. Putem de aici trage concluziaca augmentarile trebuie combinate cu o forma de tratare a dezechilibrului, singure nu sunt suficiente pentru a maximiza F1-macro.

![](images/_page_7_Figure_1.jpeg)

## **6. Ablatie dezechilibru de clase**

Distributia pe train:

- **Skin**: [196, 308, 660, 69, 668, 4023, 85] pentru [akiec, bcc, bkl, df, mel, nv, vasc]. Clasa nv domina; df si vasc sunt foarte rare.
- **Faces**: [1097, 239, 610, 4057, 1685, 600, 2146]. Happiness domina; Fear este rara.

Ponderile calculate dupa formula w\_c = N\_total / (num\_classes \* count\_c):

- Skin: [4.38, 2.79, 1.30, **12.44**, 1.29, 0.21, **10.10**] df si vasc au ponderi extrem de mari.
- Faces: [1.36, **6.24**, 2.44, 0.37, 0.89, 2.48, 0.70] Fear are pondere mare.

Ponderile au fost folosite in nn.CrossEntropyLoss(weight=...). CNN cu BN + augmentari full:

| Dataset | Experiment        | Val acc | F1-macro | F1-micro |
|---------|-------------------|---------|----------|----------|
| skin    | 09 fara imbalance | 0.7214  | 0.4171   | 0.7214   |
| skin    | 10 weighted CE    | 0.5292  | 0.3896   | 0.5292   |
| faces   | 09 fara imbalance | 0.5885  | 0.3899   | 0.5885   |
| faces   | 10 weighted CE    | 0.4584  | 0.3433   | 0.4584   |

Vedem cum weighted CE a redus accuratetea cu mult iar modelul nu mai e recompensat pentru a prezice mereu clasa majoritara. Dar, la 15 epoci, F1-macro a iesit usor mai mic decat baseline-ul fara imbalance. Cauza probabila este ca ponderile foarte mari (df: 12.44, vasc: 10.10) destabilizeaza gradientii in absenta unui warm-up sau a unei rate de invatare mai mici. O combinatie sampler + loss ponderat, sau focal loss cu gamma=2, ar fi probabil mai potrivita pentru seturile foarte dezechilibrate.

![](images/_page_8_Figure_2.jpeg)

Comparatia arata ca augmentarile cresc in general acuratetea, mai ales pe faces unde varianta full ajunge la cea mai buna acuratete. Totusi, F1-macro nu creste in aceeasi masura, ceea ce inseamna ca augmentarile ajuta generalizarea globala, dar nu rezolva singure dezechilibrul dintre clase.

![](images/_page_9_Figure_0.jpeg)

Pentru faces, weighted CE creste atentia asupra claselor rare, dar introduce multe confuzii intre emotii apropiate vizual, precum Happiness, Sadness si Neutral. Rezultatul confirma ca ponderarea simpla a loss-ului nu este suficienta in aceasta configuratie si ar necesita tuning suplimentar.

# **7. Finetuning ResNet18**

#### Procedura:

- ResNet18 pre-antrenat pe ImageNet (weights=IMAGENET1K\_V1).
- Resize la **224x224**, normalizare cu statisticile **ImageNet**.
- **Backbone frozen** (requires\_grad=False pe toate ponderile in afara capului).
- BatchNorm pre-antrenat **frozen in modul eval() pe tot parcursul antrenarii**, ca sa nu corupem running stats invatate pe ImageNet.
- Optimizator Adam pe parametrii antrenabili, lr=1e-3.
- Doua variante: **fara warmup** vs **warmup liniar 3 epoci + CosineAnnealingLR** pe restul.

| Dataset | Experiment                 | Best ep | Val acc | F1-macro | F1-micro | Val loss |
|---------|----------------------------|---------|---------|----------|----------|----------|
| skin    | 11 ResNet18<br>fara warmup | 13      | 0.7434  | 0.4878   | 0.7434   | 0.7143   |
| skin    | 12 ResNet18<br>cu warmup   | 15      | 0.7424  | 0.4282   | 0.7424   | 0.7065   |
| faces   | 11 ResNet18<br>fara warmup | 7       | 0.5700  | 0.4270   | 0.5700   | 1.2498   |
| faces   | 12 ResNet18<br>cu warmup   | 7       | 0.5678  | 0.4285   | 0.5678   | 1.2544   |

Din tabel observam cum pe skin, ResNet18 cu backbone frozen depaseste clar cel mai bun CNN propriu pe F1-macro (0.488 vs 0.430). Texturile / culorile invatate pe ImageNet transfera bine la leziunile dermatoscopice. Pe faces, ResNet18 ramane in urma fata de CNN propriu cu BN (F1-macro 0.43 vs 0.48), pentru ca emotiile faciale sunt mai indepartate semantic de obiectele ImageNet. Diferenta intre cu si fara warmup este mica pentru ca singurul lucru antrenabil e capul, deci gradientii initiali nu deranjeaza backbone-ul si warmup-ul nu mai e neaparat necesar.

![](images/_page_10_Figure_1.jpeg)

Pentru ResNet18 pe skin, loss-ul de validare scade rapid la inceput si apoi se stabilizeaza, iar acuratetea de validare ramane ridicata. Curbele arata ca transfer learning-ul ajuta mult, deoarece modelul porneste deja de la trasaturi vizuale utile invatate pe ImageNet.

![](images/_page_10_Figure_3.jpeg)

ResNet18 recunoaste mai bine clase precum mel, bcc si vasc fata de CNN-ul propriu, ceea ce explica F1-macro mai mare. Totusi, clasa nv ramane dominanta, iar unele leziuni bkl si mel sunt inca confundate cu nv, semn ca dezechilibrul afecteaza si modelul pre-antrenat.

![](images/_page_11_Figure_1.jpeg)

Pe faces, ResNet18 cu warmup imbunatateste treptat acuratetea, dar ramane sub CNN-ul propriu cu BatchNorm. Curbele sugereaza ca backbone-ul inghetat nu se adapteaza suficient la expresii faciale, deoarece se antreneaza doar capul final.

# **7.1 Finetuning hi-score pentru Kaggle**

Dupa ablatia ceruta cu ResNet18 frozen, am adaugat o analiza extra orientata spre cresterea scorului Kaggle. Diferenta principala fata de varianta initiala este ca nu am mai antrenat doar capul final, ci am deblocat partial backbone-ul preantrenat. Astfel, modelul poate adapta si o parte din filtrele ImageNet la domeniul specific: leziuni dermatoscopice si expresii faciale.

Au fost testate trei variante: ResNet18 cu layer4 deblocat, ResNet18 cu layer3 si layer4 deblocate, respectiv MobileNetV2 cu ultimele blocuri de feature extraction deblocate. Pentru toate variantele am folosit resize 224x224, normalizare ImageNet, augmentari mai potrivite pentru finetuning, AdamW cu learning rate diferit pentru backbone si classifier, warmup + cosine decay, label smoothing 0.05 si ponderi de clase mai blande.

Ponderile de clase au fost calculate cu sqrt si clamp, nu direct invers proportional cu frecventa. Aceasta alegere evita instabilitatea observata la weighted CE, unde clasele foarte rare primeau ponderi prea mari. BatchNorm a ramas inghetat, deoarece batch size-ul folosit la finetuning este mic.

#### **Rezultate locale pentru finetuning hi-score:**

| Dataset | Experiment              | Best ep | Val acc | F1-macro | Val loss | Observatie                                    |
|---------|-------------------------|---------|---------|----------|----------|-----------------------------------------------|
| skin    | 13 ResNet18 layer4      | 26      | 0.803   | 0.691    | 1.171    | imbunatatire mare<br>fata de ResNet<br>frozen |
| skin    | 14 ResNet18<br>layer3+4 | 18      | 0.796   | 0.695    | 1.145    | cel mai bun local pe<br>skin                  |
| skin    | 15 MobileNetV2          | 28      | 0.779   | 0.640    | 1.193    | bun, dar sub<br>ResNet18 layer3+4             |
| faces   | 13 ResNet18 layer4      | 27      | 0.768   | 0.677    | 1.008    | imbunatatire mare<br>fata de ResNet<br>frozen |
| faces   | 14 ResNet18<br>layer3+4 | 22      | 0.800   | 0.708    | 0.927    | cel mai bun local pe<br>faces                 |
| faces   | 15 MobileNetV2          | 30      | 0.763   | 0.674    | 1.005    | stabil, dar sub<br>ResNet18 layer3+4          |

Comparativ cu ResNet18 frozen, deblocarea partiala a backbone-ului a produs cea mai mare imbunatatire din tot raportul. Pe skin, F1-macro local a crescut de la 0.4878 la 0.695, iar pe faces de la 0.4285 la 0.708. Acest lucru arata ca simpla antrenare a capului final nu este suficienta pentru aceste seturi, iar adaptarea ultimelor blocuri convolutionale este mult mai eficienta.

![](images/_page_12_Figure_1.jpeg)

Pentru skin, modelul ResNet18 cu layer3 si layer4 deblocate converge mult mai bine decat varianta frozen. Acuratetea de validare trece de 0.79, iar F1-macro ajunge peste pragul local pentru ResNet18, ceea ce confirma ca fine-tuning-ul partial este mai potrivit decat feature extraction simplu.

![](images/_page_12_Figure_3.jpeg)

Matricea de confuzie arata o distributie mai buna a predictiilor intre clase fata de modelele anterioare. Clasa nv ramane dominanta, dar modelul recunoaste mai bine clasele minoritare precum akiec, bcc, mel si vasc, ceea ce explica cresterea importanta a F1-macro.

![](images/_page_13_Figure_0.jpeg)

Pentru faces, curbele arata o crestere constanta a performantei pana spre finalul antrenarii. Diferenta fata de ResNet18 frozen este clara: prin deblocarea layer3 si layer4, modelul se poate adapta la trasaturi specifice expresiilor faciale, nu doar la feature-uri generale ImageNet.

![](images/_page_13_Figure_2.jpeg)

Matricea de confuzie pentru faces arata imbunatatiri clare pe clasele dominante Happiness, Neutral si Sadness, dar si rezultate mai bune pe unele clase rare. Totusi, raman confuzii intre emotii apropiate vizual, in special Sadness, Neutral si Happiness, ceea ce limiteaza inca F1-macro.

## **8. Monitorizarea antrenarii cu TensorBoard**

Pentru fiecare experiment am folosit cate un SummaryWriter cu director runs/{dataset}/{experiment\_name}. S-au logat ca scalare:

- Loss/train, Loss/val
- Acc/train, Acc/val
- F1\_macro/val, F1\_micro/val
- LR (rata de invatare)

![](images/_page_14_Figure_0.jpeg)

In TensorBoard se observa evolutia F1-macro pe validare pentru trei modele reprezentative pe setul faces: MLP baseline, CNN cu augmentari full si ResNet18 imbunatatit. Modelul ResNet18 cu fine-tuning partial obtine cea mai buna performanta, ceea ce confirma ca deblocarea unei parti din backbone ajuta mai mult decat antrenarea unui model simplu de la zero.

![](images/_page_14_Figure_2.jpeg)

Comparatia dintre CNN cu augmentari full, varianta fara tratarea dezechilibrului si varianta cu weighted CE arata ca ponderarea simpla a loss-ului nu a imbunatatit F1-macro in aceasta configuratie. Weighted CE a redus influenta clasei dominante, dar a introdus confuzii suplimentare intre clasele minoritare.

## **9. Rezultate finale**

Sumarul celor mai bune modele per dataset :

| Dataset | Model                               | Best local F1-<br>macro | Local acc | Observatie                              |
|---------|-------------------------------------|-------------------------|-----------|-----------------------------------------|
| skin    | MLP fara dropout (01)               | 0.3695                  | 0.7064    | baseline                                |
| skin    | CNN cu BN (04)                      | 0.4298                  | 0.7299    | cel mai bun CNN propriu                 |
| skin    | ResNet18 frozen fara warmup<br>(11) | 0.4878                  | 0.7434    | finetuning cerut in ablatia<br>initiala |
| skin    | ResNet18 layer3+4 hi-score (14)     | 0.695                   | 0.796     | cel mai bun local overall               |
| faces   | MLP fara dropout (01)               | 0.4149                  | 0.5302    | baseline                                |
| faces   | CNN cu BN (04)                      | 0.4804                  | 0.6113    | cel mai bun CNN propriu                 |
| faces   | ResNet18 frozen cu warmup<br>(12)   | 0.4285                  | 0.5678    | finetuning cerut in ablatia<br>initiala |
| faces   | ResNet18 layer3+4 hi-score (14)     | 0.708                   | 0.800     | cel mai bun local overall               |

## **10. Submisii Kaggle**

Pe Kaggle am obtinut urmatoarele rezultate:

- "**Vai de pielea mea" - 0.71716**
- "**You're on candid camera" - 0.71566**

# **11. Curriculum learning**

Am folosit iimplementarea self-paced: la fiecare epoca dupa prima, se calculeaza loss per exemplu cu modelul curent, se sorteaza, se pastreaza fractia "usoara" sub un cuantil care creste cu epoca (q = 0.3 + 0.1 \* epoch), iar antrenarea continua doar pe acest subset. Validarea s-a facut intotdeauna pe setul complet de val.

Rezultate (15 epoci, CNN cu BN, augmentari full):

- **skin**: best F1-macro **0.352** la epoca 11 sub baseline-ul CNN+BN fara curriculum (0.430).
- **faces**: best F1-macro **0.374** la epoca 15 sub baseline-ul CNN+BN (0.480).

**Observam ca** in setarea curenta, curriculum-ul a invatat foarte rapid pe exemplele "usoare" (train acc 100% in epocile 3-4 si val loss > 4 si a facut overfit pe subsetul mic), apoi a recuperat partial cand subsetul a crescut spre epoca 8. Proxy-ul de dificultate folosit (loss-ul propriu al modelului) nu pare suficient pe seturile noastre.

![](images/_page_15_Figure_10.jpeg)

In curriculum learning pe skin, train accuracy ajunge foarte repede aproape de 100%, in timp ce loss-ul de validare creste puternic in primele epoci. Acest lucru arata ca modelul supra-invata subsetul de exemple usoare, iar introducerea treptata a exemplelor grele nu reuseste sa depaseasca baseline-ul CNN.