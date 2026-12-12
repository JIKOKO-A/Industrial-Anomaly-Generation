---
title: "Synthèse conditionnelle de défauts industriels localisés par diffusion"
subtitle: "IndustryGuard Gen — conception et étude pilote sur MVTec AD"
lang: fr
---

<div class="author-block">
<p>Chakri Mohamed Aymen, REBAI Ayoub</p>
<p>EMSI</p>
<p>Encadrement : Oumayma Ouedrhiri</p>
</div>

::: {.abstract}

### Résumé

La génération de défauts localisés à partir d’images saines peut fournir des
exemples supplémentaires à l’inspection industrielle, à condition de préserver
le contexte intact. Nous présentons IndustryGuard Gen, un pipeline qui
construit des cibles à partir d’une image saine, d’un masque et d’une texture
donneuse, puis entraîne un DDPM conditionnel à les reproduire par complétion
de région (inpainting).
L’échantillonnage DDIM et la composition finale imposent que les changements
restent dans la région masquée.

L’étude porte sur les 15 catégories de l’installation MVTec AD locale
(3 629 images saines d’entraînement et 1 725 images de test). La référence
PaDiM atteint une AUROC macro image/pixel de 0,846/0,930. Dans un pilote
multi-catégorie avec 32 échantillons synthétiques et 8 époques, le U-Net
supervisé entraîné sur des cibles DDPM atteint 0,755/0,750, contre
0,665/0,596 pour le même réseau entraîné sur des cibles procédurales. La
variante DDPM dépasse la variante procédurale dans 11 catégories sur 15 pour
chaque métrique, mais reste en retrait de PaDiM en moyenne macro. Les scores du
test officiel sont exploratoires : ce split a été consulté pendant le
développement. La qualité visuelle du générateur reste variable selon la
catégorie, malgré la préservation des pixels hors masque.

**Mots-clés :** détection d’anomalies, vision industrielle, défauts synthétiques,
diffusion, inpainting, MVTec AD.

:::

## I. Introduction

En inspection industrielle, les images sans défaut sont souvent plus faciles
à réunir que des exemples annotés couvrant toute la variété des anomalies.
Générer des défauts à partir d’images saines est une façon d’augmenter les
données d’apprentissage, mais l’exemple créé doit rester cohérent avec son
support et modifier seulement une zone définie.

IndustryGuard Gen étudie cette contrainte sous la forme d’un inpainting
conditionnel : l’image saine fournit le contexte, un masque désigne la région
ciblée et une texture donneuse sert à construire la cible d’apprentissage.
Un U-Net apprend ensuite, dans un processus DDPM, à prédire le bruit associé à
cette cible. À l’inférence, DDIM produit la région modifiée et la composition
finale recopie les pixels intacts depuis l’image d’origine.

Le projet utilise l’ensemble local MVTec AD, organisé en 15 catégories.
`bottle` et `wood` ont d’abord servi de catégories pilotes, représentant
respectivement un objet manufacturé et une texture. Un second pilote étend le
DDPM et la comparaison des détecteurs aux 15 catégories. Les images et masques
du test officiel ne sont pas utilisés pour l’entraînement ; les validations
synthétiques reposent sur des paires distinctes construites à partir des images
saines. Le test officiel ayant été consulté pendant le développement, ses
résultats sont descriptifs et non confirmatoires.

L’article décrit la construction des paires, le modèle de diffusion et ses
contrôles, puis compare PaDiM sain-seul à un U-Net supervisé entraîné sur des
cibles procédurales ou générées par DDPM. Cette comparaison distingue la
capacité à apprendre les défauts synthétiques du transfert vers les anomalies
du test officiel.

## II. État de l’art

CutPaste construit des anomalies auto-supervisées en copiant des régions de
l’image [5], tandis que DRÆM associe des défauts synthétiques à un apprentissage
discriminatif fondé sur la reconstruction [6]. IndustryGuard Gen examine une
variante où la cible est produite par inpainting conditionné par une image saine
et un masque spatial.

Le générateur repose sur les DDPM, qui apprennent à inverser un processus
gaussien en prédisant le bruit ajouté à chaque étape [1]. À l’inférence, DDIM
permet d’emprunter une trajectoire non markovienne avec moins d’étapes, sans
réentraîner le réseau [2]. Pour la détection sain-seul, PaDiM modélise les
distributions de descripteurs locaux d’un réseau pré-entraîné [4] ; il sert ici
de référence aux détecteurs supervisés sur cibles synthétiques. MVTec AD fournit
les images saines d’apprentissage, les anomalies de test et les masques
pixelaires associés [3].

## III. Données et protocole

### A. MVTec AD

MVTec AD est un jeu de données de référence pour la détection d’anomalies
visuelles industrielles [3]. Le dépôt attend une organisation par catégorie
contenant notamment `train/good`, `test` et `ground_truth`. Le chargeur
`MvtecADDataset` n’indexe que `train/good` lorsque le mode entraînement est
sélectionné. Pour le test, il associe aux images leurs étiquettes et masques.

Le jeu local contient les 15 catégories. Le tableau 1 donne le nombre d’images
saines dans `train/good` et le nombre total d’images dans `test` pour chaque
catégorie.

| Catégorie | Type visuel | Train sain | Test |
|---|---|---:|---:|
| `bottle` | Objet | 209 | 83 |
| `cable` | Objet | 224 | 150 |
| `capsule` | Objet | 219 | 132 |
| `carpet` | Texture | 280 | 117 |
| `grid` | Texture | 264 | 78 |
| `hazelnut` | Objet | 391 | 110 |
| `leather` | Texture | 245 | 124 |
| `metal_nut` | Objet | 220 | 115 |
| `pill` | Objet | 267 | 167 |
| `screw` | Objet | 320 | 160 |
| `tile` | Texture | 230 | 117 |
| `toothbrush` | Objet | 60 | 42 |
| `transistor` | Objet | 213 | 100 |
| `wood` | Texture | 247 | 79 |
| `zipper` | Objet | 240 | 151 |
| **Total** | **15 catégories** | **3 629** | **1 725** |

**Tableau 1 —** Distribution des images par catégorie dans le jeu local. Le
compte de test inclut les images `good` et anormales.

<figure>
<img src="figures/mvtec_categories.png" alt="Mosaïque d'images saines représentatives des quinze catégories MVTec AD.">
<figcaption><strong>Fig. 1.</strong> Exemples sains issus de <code>train/good</code>, un par catégorie. La mosaïque met en regard les objets manufacturés et les textures répertoriés au tableau 1.</figcaption>
</figure>

Pour les expériences structurées avec la graine 0, les 209 images saines de
`bottle` sont réparties en 167 images d’entraînement et 42 de validation ;
`wood` compte 247 images, réparties en 198 et 49. Le pilote étendu applique le
même découpage à chaque catégorie ; les donneurs de validation proviennent de
leur partition saine dédiée, distincte de l’entraînement. La validation
synthétique mesure le comportement sur des exemples construits par la
procédure ; les résultats du test officiel, rapportés à part, évaluent le
détecteur sur les anomalies du benchmark.

### B. Construction des exemples synthétiques

Chaque exemple associe :

- **condition** : une image saine ;
- **masque** : une région irrégulière construite à partir d’une forme elliptique
  perturbée par un bruit spatial basse fréquence ;
- **cible** : une version de l’image modifiée localement avec une texture
  empruntée à une autre image saine de la même partition.

Les masques couvrent initialement une fraction de 2 à 15 % de l’image. Le style
`structured` applique au donneur une variation de contraste et de luminosité
modérée, un champ basse fréquence et un grain faible. Les pixels à l’extérieur
du masque sont copiés depuis la condition. Cette progression transforme une
augmentation fortement aléatoire en une source de supervision contrôlée, dont
l’apparence peut être comparée et ajustée de manière reproductible.

<figure>
<img src="figures/pair_construction.svg" alt="Étapes de construction d'une cible synthétique locale à partir d'une condition saine, d'un masque et d'un donneur.">
<figcaption><strong>Fig. 2.</strong> Construction d’une paire conditionnelle. La transformation du donneur ne remplace que la région définie par le masque ; les pixels du contexte sain sont préservés.</figcaption>
</figure>

### C. Raffinement de la génération

Les premiers essais ajoutaient du grain et des variations chromatiques à
l’image saine. Le transfert d’une texture donneuse de même catégorie a apporté
une structure issue des données ; le style `structured` en a ensuite atténué
les variations de couleur et de luminosité, tout en fondant davantage le bord
du masque. Le tableau 2 résume les étapes conservées dans le protocole.

| Étape | Modification apportée | Contrôle associé |
|---|---|---|
| Masques procéduraux | Régions irrégulières de taille et d’orientation variables | Vérification de la localisation et de la fraction masquée |
| Texture donneuse | Remplacement du bruit aléatoire par un patch dérivé d’une autre image saine | Comparaison visuelle des cibles sur `bottle` et `wood` |
| Style `structured` | Jitter réduit, champ de luminosité basse fréquence, grain plus faible et bord fondu | Comparaison contrôlée sur huit paires |
| Composition locale | Copie des pixels de l’image conditionnelle hors masque | Erreur maximale hors masque de 0 dans les exemples de comparaison |

**Tableau 2 —** Étapes de raffinement des exemples synthétiques. Le style
structuré conserve une apparence liée à la texture du donneur tout en limitant
les variations ajoutées par la transformation.

### D. Séparation des données

La séparation suit trois règles :

1. les partitions d’entraînement et de validation DDPM utilisent seulement les
   images saines d’entraînement ;
2. les donneurs de texture sont sélectionnés dans la partition correspondant
   à l’exemple ;
3. le test officiel est chargé uniquement lors d’une évaluation explicitement
   demandée.

Le pilote du détecteur a évalué le test officiel avec 32 exemples synthétiques
et 8 époques d’entraînement, après fixation de la configuration. Ces résultats
constituent une première mesure du transfert des défauts synthétiques vers les
anomalies réelles.

## IV. Méthode

### A. Vue d’ensemble

La chaîne relie les images saines à la génération et à l’évaluation. La sortie
du DDPM est composée avec l’image originale : en dehors du masque, l’image
saine est rétablie exactement à la dernière étape.

<figure>
<img src="figures/industryguard_pipeline.svg" alt="Flux de données et d’évaluation d’IndustryGuard Gen.">
<figcaption><strong>Fig. 3.</strong> Chaîne expérimentale. Le test officiel reste séparé de l’apprentissage du générateur et des détecteurs ; il est utilisé pour l’évaluation après fixation de la configuration.</figcaption>
</figure>

### B. Génération conditionnelle par diffusion

Soit \(x_0\) la cible synthétique normalisée, \(c\) l’image saine, \(m\) le
masque binaire et \(t\) l’indice de diffusion. Le processus direct ajoute un
bruit gaussien \(\epsilon\) :

> **q(xₜ | x₀) :** xₜ = √(ᾱₜ) x₀ + √(1 − ᾱₜ) ε, ε ∼ N(0, I).

L’architecture du réseau conditionnel est résumée à la figure 4.

<figure class="architecture-figure">
<img src="figures/conditional_ddpm_unet.svg" alt="U-Net conditionnel et processus de débruitage.">
<figcaption><strong>Fig. 4.</strong> U-Net conditionnel à deux réductions de résolution. Le masque est une condition d’entrée et pondère la perte de prédiction du bruit ; les connexions de saut transmettent les détails spatiaux.</figcaption>
</figure>

Le U-Net reçoit la concaténation de l’image bruitée RGB, de l’image saine RGB
et du masque à un canal : sept canaux au total. Un embedding sinusoïdal du
temps est projeté dans les blocs résiduels. Le réseau prédit le bruit
\(ε_θ(xₜ, c, m, t)\). La fonction de perte quadratique pondère davantage les
pixels du masque ; le poids appliqué à l’extérieur du masque est fixé à 0,05.
Les images sont représentées sur \([0,1]\) dans le jeu de données, puis
normalisées sur \([-1,1]\) dans le processus de diffusion.

Le modèle est un U-Net compact à deux réductions de résolution, avec blocs
résiduels conditionnés par le temps et connexions de saut. La chaîne de
diffusion comporte 1 000 pas, avec une taille d’image de 128 × 128 et 16 canaux
de base dans les longues exécutions. Le script d’entraînement standard maintient
une moyenne mobile exponentielle (EMA) des paramètres. Les premières
expériences diagnostiques de généralisation utilisaient les poids bruts. Une
répétition contrôlée conserve désormais les poids bruts et EMA, puis compare
leurs sorties sur les mêmes conditions, masques et bruits d’échantillonnage.

### C. Échantillonnage et préservation

L’inférence démarre avec du bruit dans la région masquée et une trajectoire
bruitée connue dérivée de l’image conditionnelle hors masque. À chaque étape,
les pixels intacts sont réimposés sur cette trajectoire. Le débruitage utilise
DDIM ; le nombre d’étapes peut être inférieur aux 1 000 pas de la chaîne
d’entraînement. À la fin, les pixels non masqués sont remplacés directement
par ceux de la condition.

Cette composition impose la préservation numérique des régions intactes. La
texture produite dans le masque est examinée par inspection visuelle et par
son effet sur le détecteur, deux contrôles complémentaires de la contrainte
pixel à pixel.

### D. Vérification et calibration du générateur

Le développement du générateur a combiné tests mathématiques et expériences
contrôlées. Un prédicteur-oracle qui connaît le bruit injecté vérifie la
cohérence de `q_sample` et de la reconstruction DDIM. Un second diagnostic
entraîne le modèle sur une seule paire fixe : après 5 000 pas, la MAE dans le
masque atteint 0,051, tandis que l’erreur maximale hors masque reste à
\(1,49 × 10^{-8}\). Cette expérience confirme l’ajustement de la paire et
l’intégrité de la composition.

Les essais de généralisation ont progressé d’exécutions courtes vers 10 000 pas
cumulés, avec cibles structurées et deux graines. Les anciens diagnostics
conservaient les poids bruts ; la répétition multi-catégorie compare maintenant
ces poids à leur EMA avec un bruit DDIM identique. La comparaison antérieure de
100 et 1 000 étapes DDIM a produit des aperçus visuellement comparables sur les
images tenues à l’écart. Cette observation permet d’utiliser un échantillonnage
plus court lors des itérations, tout en consacrant le budget de calcul à
l’amélioration des cibles et à la généralisation.

### E. Détecteurs comparés

PaDiM (*Patch Distribution Modeling*) modélise la distribution des
descripteurs visuels par position spatiale [4]. Le dépôt implémente une référence de type PaDiM, fondée sur les caractéristiques
d’un ResNet18 pré-entraîné et des distributions gaussiennes régularisées. Le
score de distance de Mahalanobis
produit une carte d’anomalie ; le modèle est ajusté sur les images saines
`train/good`.

Le comparateur supervisé est un U-Net de segmentation entraîné sur des images
saines et des paires synthétiques image-masque. Les cibles procédurales et les
cibles DDPM sont évaluées avec la même architecture et le même protocole
d’apprentissage. La fonction objectif combine une entropie croisée binaire
pondérée pour la classe anomalie et une perte Dice ; l’optimisation utilise
AdamW. PaDiM reste une référence distincte, ajustée uniquement sur les images
saines.

## V. Implémentation et environnement

Le projet est organisé en modules indépendants : `data` pour le chargement,
`synthesis` pour les exemples conditionnels, `diffusion` pour le processus
gaussien et DDIM, `models` pour le U-Net, `detection` pour les détecteurs et
`evaluation` pour les métriques. Les scripts de commande séparent
l’entraînement, l’échantillonnage et les expériences diagnostiques.

L’implémentation est en Python avec PyTorch et torchvision. L’environnement
validé est Python 3.12, PyTorch 2.15.0+cu132 et un GPU NVIDIA GeForce RTX 3050
Ti Laptop avec 4 Go de VRAM. Cette contrainte motive l’utilisation d’images
128 × 128 et de petites tailles de lot.

## VI. Protocole d’évaluation

### A. Métriques

Les résultats rapportent l’aire sous la courbe ROC (AUROC) :

- **AUROC image** : classe chaque image selon son score d’anomalie maximal ;
- **AUROC pixel** : compare les scores de tous les pixels aux masques de défaut.

Une AUROC élevée indique une meilleure séparation des exemples normaux et
anormaux dans la partition évaluée. Les valeurs de validation synthétique et celles
du test officiel ne mesurent pas la même capacité et sont présentées séparément.

### B. Expériences

L’évaluation comprend la référence PaDiM sur les 15 catégories, des
expériences initiales de génération sur `bottle` et `wood`, puis un pilote
étendu du DDPM et des détecteurs sur les 15 catégories. Le DDPM commun utilise
10 000 pas d’optimisation et une séparation graine 0 des images saines. Pour
chaque détecteur, 32 exemples synthétiques sont utilisés à l’entraînement et
8 à la validation, pendant 8 époques. Le U-Net entraîné sur cibles procédurales
et celui entraîné sur cibles DDPM partagent cette configuration. Une
comparaison distincte des poids bruts et EMA est limitée à la validation
synthétique et n’ouvre pas le test officiel.

Les scores du test MVTec sont des résultats de développement : le test a été
consulté lors du pilote `bottle`/`wood` et de la référence PaDiM sur 15
catégories. Ce split n’a pas servi à l’entraînement des modèles, mais ne
constitue donc pas une évaluation aveugle. Une validation confirmatoire
nécessiterait un jeu externe qui n’a pas influencé les choix de méthode.

Deux contrôles complètent ces mesures. Le prédicteur-oracle vérifie la
cohérence de l’échantillonnage ; l’ajustement d’une paire fixe teste le
comportement du modèle dans un cas contrôlé. Après 5 000 pas, la MAE masquée
atteint 0,051, avec une erreur maximale hors masque de \(1,49 × 10^{-8}\).

## VII. Résultats

### A. Référence sur le test officiel

| Catégorie | AUROC image | AUROC pixel |
|---|---:|---:|
| `bottle` | 0,9921 | 0,9729 |
| `cable` | 0,8471 | 0,9279 |
| `capsule` | 0,8480 | 0,9364 |
| `carpet` | 0,9382 | 0,9759 |
| `grid` | 0,6792 | 0,7976 |
| `hazelnut` | 0,5004 | 0,9436 |
| `leather` | 1,0000 | 0,9896 |
| `metal_nut` | 0,8739 | 0,9195 |
| `pill` | 0,7627 | 0,8473 |
| `screw` | 0,7813 | 0,9521 |
| `tile` | 0,8709 | 0,8798 |
| `toothbrush` | 0,8639 | 0,9479 |
| `transistor` | 0,8621 | 0,9642 |
| `wood` | 0,9421 | 0,9189 |
| `zipper` | 0,9246 | 0,9720 |
| **Moyenne macro** | **0,8458** | **0,9297** |

**Tableau 3 —** AUROC image et pixel de la référence PaDiM sur les 15
catégories MVTec AD ; la dernière ligne est la moyenne non pondérée des
catégories. Ces scores sont descriptifs, le test officiel ayant été consulté
au cours du développement.

Pour la comparaison avec les détecteurs supervisés, les résultats détaillés
sur `bottle` et `wood` sont présentés au tableau 4.

| Catégorie | Détecteur | AUROC image | AUROC pixel |
|---|---|---:|---:|
| `bottle` | U-Net, cibles procédurales | 0,5889 | 0,5222 |
| `bottle` | U-Net, cibles DDPM | 0,7714 | 0,5245 |
| `wood` | U-Net, cibles procédurales | 0,8912 | 0,6751 |
| `wood` | U-Net, cibles DDPM | 0,9193 | 0,7990 |

**Tableau 4 —** Résultats du pilote d’augmentation : U-Net entraînés avec
32 paires synthétiques pendant 8 époques. Les deux variantes partagent le même
protocole ; les valeurs de PaDiM sont présentées au tableau 3.

<figure>
<img src="figures/official_test_auc.svg" alt="AUROC de la référence PaDiM et du pilote DDPM sur le test officiel.">
<figcaption><strong>Fig. 5.</strong> AUROC de PaDiM sain-seul et des deux U-Net supervisés sur le test officiel, pour les catégories pilotes <code>bottle</code> et <code>wood</code>. Les barres distinguent la référence, les cibles procédurales et les cibles DDPM.</figcaption>
</figure>

PaDiM obtient les scores les plus élevés sur les deux catégories de ce pilote.
À protocole supervisé égal, remplacer les cibles procédurales par des cibles
DDPM relève l’AUROC image de 0,183 pour `bottle` et de 0,028 pour `wood`.
L’AUROC pixel progresse de 0,002 pour `bottle` et de 0,124 pour `wood`. Le
gain observé dépend donc de la catégorie et du niveau de mesure ; il ne suffit
pas à dépasser la référence sain-seul.

### B. Comparaison multi-catégorie sur le test officiel

Le pilote étendu entraîne, pour chaque catégorie, deux U-Net de segmentation
avec 32 exemples synthétiques et 8 époques. Les validations synthétiques
utilisent 8 exemples générés à partir des images saines tenues à l’écart. Le
tableau 5 rapporte les moyennes macro des AUROC du test officiel, avec les
résultats PaDiM déjà présentés au tableau 3.

| Méthode | AUROC image macro | AUROC pixel macro | Catégories au-dessus du procédural |
|---|---:|---:|---:|
| PaDiM sain-seul | 0,8458 | 0,9297 | — |
| U-Net, cibles structurées procédurales | 0,6653 | 0,5955 | — |
| U-Net, cibles structurées DDPM | 0,7555 | 0,7498 | 11/15 pour chaque métrique |

**Tableau 5 —** Moyennes non pondérées par catégorie sur le test officiel.
Ces scores proviennent du premier pilote, avec les poids bruts du DDPM. Les
deux variantes U-Net utilisent le même nombre de cibles et le même protocole.
Ces résultats sont exploratoires, le test ayant déjà été consulté pendant le
développement. La comparaison EMA ultérieure est évaluée sur validation
synthétique et ne recharge pas le test officiel.

Les métriques complètes par catégorie sont conservées dans les résultats
JSON associés au pilote.

### C. Répétitions sur validation synthétique

Pour estimer la variabilité liée à l’apprentissage du détecteur sans réutiliser
le test officiel, nous avons répété la comparaison entre cibles procédurales et
cibles produites par le DDPM EMA avec quatre graines de détecteur (0 à 3). Le
générateur, le découpage sain et les paires synthétiques sont identiques entre
les répétitions ; seule l’initialisation et l’ordre des mini-lots du détecteur
varient. Le tableau 6 rapporte la moyenne macro et l’écart-type empirique
entre les quatre graines.

| Cibles d’entraînement du U-Net | AUROC image synthétique macro | AUROC pixel synthétique macro | Victoires DDPM vs procédural |
|---|---:|---:|---:|
| Structurées procédurales | 0,8940 ± 0,0257 | 0,9647 ± 0,0057 | — |
| DDPM, poids EMA | 0,9557 ± 0,0158 | 0,9735 ± 0,0057 | 6,75 ± 0,96 image ; 8,00 ± 0,82 pixel |

**Tableau 6 —** Moyenne macro ± écart-type empirique sur quatre graines de
détecteur, pour huit paires synthétiques de validation par catégorie. Le test
officiel MVTec n’a pas été chargé. Cette répétition mesure la variabilité de
l’apprentissage du détecteur avec un jeu de paires fixe ; elle ne mesure ni
la variabilité du générateur ni le réalisme des générations.

Sur une comparaison distincte à graine de détecteur fixée, les poids EMA
augmentent l’AUROC image macro de 0,0135 par rapport aux poids bruts, mais
réduisent l’AUROC pixel macro de 0,0035. L’EMA améliore donc la MAE vers les
cibles de supervision sans apporter un gain uniforme de détection synthétique.
La proximité de la cible synthétique et l’aptitude du détecteur à reconnaître
ces exemples sont des mesures distinctes.

Le remplacement des cibles procédurales par les cibles DDPM relève la moyenne
macro de 0,0902 en AUROC image et de 0,1543 en AUROC pixel. Le gain est observé
dans 11 catégories sur 15 pour chacune des deux métriques. PaDiM demeure
toutefois supérieur en moyenne macro : le U-Net DDPM est en retrait de 0,0903
en AUROC image et de 0,1799 en AUROC pixel. La validation synthétique est
souvent proche de 1,0 avec seulement huit paires ; elle ne permet pas
d’inférer la qualité visuelle ni le transfert aux défauts industriels.

Les métriques catégorie par catégorie et le résumé des quatre graines sont
conservés dans les fichiers JSON des expériences, calculés par le script
d’agrégation du projet.

Le diagnostic du DDPM commun montre une diminution de la perte de prédiction du
bruit, de 0,9424 en moyenne sur les 50 premiers pas à 0,0186 sur les 50
derniers. Sur 30 exemples tenus à l’écart, l’erreur maximale hors masque est
de \(1,49 × 10^{-8}\), ce qui confirme la composition locale. L’inspection
visuelle révèle néanmoins des textures masquées variables et des artefacts
pour certaines catégories ; la baisse de perte ne constitue pas un score de
réalisme.

### D. Validation initiale sur défauts synthétiques tenus à l’écart

| Catégorie | Style d’entraînement du détecteur | AUROC image synthétique | AUROC pixel synthétique |
|---|---|---:|---:|
| `bottle` | Procédural structuré | 1,000 | 0,9877 |
| `bottle` | DDPM structuré | 1,000 | 0,9947 |
| `wood` | Procédural structuré | 0,8281 | 0,9950 |
| `wood` | DDPM structuré | 1,000 | 0,9970 |

**Tableau 7 —** Validation initiale des détecteurs sur des paires synthétiques
tenues à l’écart (64 exemples d’entraînement et 16 de validation par catégorie).

Ces validations synthétiques initiales utilisent 64 exemples d’entraînement et
16 de validation par catégorie sur `bottle` et `wood`. Les AUROC élevées
montrent que les détecteurs
apprennent des signaux cohérents avec les défauts produits par la procédure
synthétique. Elles complètent les mesures sur le test officiel en évaluant une
étape différente de la chaîne.

<figure>
<img src="figures/ddpm_heldout_examples.png" alt="Images saines, cibles synthétiques et générations DDPM tenues à l’écart.">
<figcaption><strong>Fig. 6.</strong> Exemples tenus à l’écart : <code>bottle/016</code> et <code>wood/150</code>, DDPM structuré, graine 0, après 10 000 pas cumulés. Sur huit exemples, le changement moyen dans le masque est de 0,0779 ; l’erreur maximale hors masque est de 1,49 × 10<sup>−8</sup>.</figcaption>
</figure>

Les échantillons de la seconde graine complètent cette inspection par une
variation des textures produites. Le diagnostic sur une paire fixe complète
l’évaluation de généralisation : après 5 000 pas, la MAE masquée atteint 0,051,
tandis que l’erreur maximale hors masque reste à \(1,49 × 10^{-8}\).

## VIII. Discussion

Les résultats distinguent deux questions souvent confondues. Sur des paires
synthétiques tenues à l’écart, les détecteurs apprennent le signal associé aux
masques et aux textures produites. Sur le test MVTec AD, les cibles DDPM
améliorent la moyenne macro par rapport aux cibles procédurales, mais PaDiM
reste supérieur et la qualité visuelle des générations varie selon la
catégorie. L’EMA réduit l’erreur moyenne vers les cibles synthétiques, mais ne
fait pas progresser toutes les métriques du détecteur sur la validation
synthétique. L’évaluation synthétique ne prédit donc pas, à elle seule, le
transfert vers les défauts réels.

Le développement a également séparé les contrôles d’implémentation de la
mesure de performance : prédiction-oracle et paire fixe vérifient le processus
de diffusion, la composition teste la préservation hors masque, puis le pilote
multi-catégorie examine la généralisation. Cette première comparaison reste
limitée à 32 exemples synthétiques par catégorie et 8 époques ; les répétitions
de graines évaluent seulement la variabilité d’entraînement du détecteur sur
des paires fixes.
Comme le test officiel a été consulté pendant le développement, une évaluation
confirmatoire nécessitera plusieurs graines, une sélection des paramètres sur
validation et un jeu externe qui n’a pas influencé les choix de méthode.

## IX. Conclusion

IndustryGuard Gen réunit la construction de défauts localisés, leur génération
par DDPM conditionnel et une comparaison exploratoire des détecteurs sur les
15 catégories de MVTec AD. La composition garantit la conservation numérique
des régions hors masque. Les cibles DDPM améliorent la moyenne macro du
détecteur supervisé par rapport aux cibles procédurales, sans dépasser PaDiM ;
la qualité visuelle reste variable et les résultats du test ne sont pas
confirmatoires. La suite du travail devra renforcer la qualité des générations
et évaluer les modèles sur des données indépendantes.

## X. Références

1. J. Ho, A. Jain et P. Abbeel, « Denoising Diffusion Probabilistic Models »,
   *Advances in Neural Information Processing Systems*, vol. 33, 2020,
   p. 6840–6851.
2. J. Song, C. Meng et S. Ermon, « Denoising Diffusion Implicit Models »,
   *International Conference on Learning Representations (ICLR)*, 2021.
3. P. Bergmann, M. Fauser, D. Sattlegger et C. Steger, « MVTec AD — A
   Comprehensive Real-World Dataset for Unsupervised Anomaly Detection »,
   *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern
   Recognition (CVPR)*, 2019, p. 9592–9600.
4. T. Defard, A. Setkov, A. Loesch et R. Audigier, « PaDiM: a Patch
   Distribution Modeling Framework for Anomaly Detection and Localization »,
   *International Conference on Pattern Recognition (ICPR)*, 2021,
   p. 475–489.
5. C.-L. Li, K. Sohn, J. Yoon et T. Pfister, « CutPaste: Self-Supervised
   Learning for Anomaly Detection and Localization », *Proceedings of the
   IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*,
   2021, p. 9659–9669, doi: 10.1109/CVPR46437.2021.00954.
6. V. Zavrtanik, M. Kristan et D. Skočaj, « DRÆM — A Discriminatively Trained
   Reconstruction Embedding for Surface Anomaly Detection », *Proceedings of
   the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2021,
   p. 8310–8319, doi: 10.1109/ICCV48922.2021.00822.

**Source et licence des données :** [MVTec AD](https://www.mvtec.com/research-teaching/datasets/mvtec-ad),
distribué sous licence CC BY-NC-SA 4.0. Toute réutilisation ou redistribution
doit respecter les conditions officielles de la licence.
