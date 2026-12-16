# Audit détaillé des datasets avant la phase modeling

**Projet :** Chronic Disease Project - méthodologie TDSP  
**Date :** 29 novembre 2026  
**Périmètre :** inventaire, compréhension, nettoyage, préparation, splits, préprocesseurs et accès modeling.

## Conclusion exécutive

Le pipeline passe les contrôles techniques Phase 5 dans les deux modes. Les splits D8/D10 sont désormais groupés par profil répété, D15 par lésion; D4/time et les colonnes D7 très associées sont exclus prudemment en sans_fuite. Les imputers ajoutent des indicateurs de valeurs manquantes. Les rapports signalent les décisions restantes au lieu de masquer les incertitudes.

Le socle est accessible à la phase modeling exploratoire. D10 nécessite encore une revue de labels (19 profils répétés contradictoires, 38 lignes); les décisions cliniques et de cible D5, D7 et autres restent à documenter avant comparaison finale.

## Contrôles techniques

- Compréhension et nettoyage terminés pour les 16 datasets.
- Vérificateur Phase 5 exécuté pour sans_fuite et fidele_article; résultats détaillés dans chaque verification_report.csv.
- Les transformations enregistrées se reconstruisent depuis les splits bruts; le prétraitement s'ajuste dans le Pipeline pour une CV valide.
- D10 conserve sa ligne sans cible hors apprentissage supervisé; les profils à labels contradictoires restent présents et groupés.
- D15 conserve les lésions séparées entre train et test et associe les 10 015 images aux chemins locaux.

## Recommandations générales modeling

- Utiliser charger_donnees_modeling() et construire_pipeline_modeling() de src/modeling_data.py.
- Pour la CV, ajuster imputation, indicateurs, catégories et échelles dans chaque fold via le Pipeline; ne pas utiliser X_train_processed comme entrée de CV.
- Garder le test final à l'écart de la sélection; reporter balanced accuracy, macro-F1 et métriques par classe pour les données déséquilibrées.
- Utiliser des folds groupés pour D8, D10 et D15; pour D15, le groupe est lesion_id.
- Utiliser sans_fuite comme base d'évaluation. fidele_article conserve la fuite connue D12/id.

## Audit dataset par dataset

### D1 - Heart Disease Dataset (Comprehensive)

- **Effectifs :** 1190 brutes; 918 après nettoyage; 918 étiquetées; 734/184 train/test.
- **Cible et classes :** target; 2 classes; 1:508 | 0:410; ratio max/min 1.239.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 272 lignes ont été supprimées (1 190 vers 918). Les zéros de cholesterol et resting bp s sont convertis en manquants sur hypothèse clinique non confirmée.
- **Action :** Vérifier la provenance des répétitions et garder une analyse de sensibilité; les effectifs ne sont pas comparables directement à l'article.

### D2 - Health care: Heart attack possibility

- **Effectifs :** 303 brutes; 303 après nettoyage; 303 étiquetées; 242/61 train/test.
- **Cible et classes :** num; 2 classes; 0:164 | 1:139; ratio max/min 1.180.
- **Split :** train_test_split(stratifie); statut de décision: OK.
- **Constat :** La cible num est regroupée en binaire: 0 sain, 1-4 malade. Le fichier donne 164/139, avec six valeurs manquantes dans le jeu nettoyé; l'article compte un cas de plus dans le groupe positif.
- **Action :** Confirmer le regroupement et le décalage avec la source. Conserver le mapping et les métriques binaires.

### D3 - Heart Disease Dataset

- **Effectifs :** 1025 brutes; 302 après nettoyage; 302 étiquetées; 241/61 train/test.
- **Cible et classes :** target; 2 classes; 1:164 | 0:138; ratio max/min 1.188.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 723 répétitions sont supprimées (1 025 vers 302); la réduction d'effectif est majeure. La classe positive est AUTO et les transformations ca=4/thal=0 reposent sur une hypothèse.
- **Action :** Confirmer la structure de copies du fichier source et la classe positive. Ne pas comparer directement le score à l'article.

### D4 - Heart Failure Prediction

- **Effectifs :** 299 brutes; 299 après nettoyage; 299 étiquetées; 239/60 train/test.
- **Cible et classes :** death_event; 2 classes; 0:203 | 1:96; ratio max/min 2.115.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 299 lignes, classes 203/96, ratio 2,115. time est une durée de suivi; elle est exclue du mode sans_fuite, faute de preuve qu'elle soit disponible avant prédiction, et conservée dans le mode fidèle.
- **Action :** Faire des résultats sans_fuite le baseline. Réintroduire time uniquement si son accessibilité temporelle est documentée.

### D5 - Liver Disorders

- **Effectifs :** 345 brutes; 341 après nettoyage; 341 étiquetées; 272/69 train/test.
- **Cible et classes :** selector; 2 classes; 1:199 | 0:142; ratio max/min 1.401.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** selector est la cible provisoire, mais ressemble à un marqueur de partition; UCI décrit drinks. La sémantique de la cible et le rôle de drinks ne sont donc pas établis.
- **Action :** Résoudre l'objectif de prédiction avec la définition de l'étude avant toute conclusion. Classe positive également à confirmer.

### D6 - Indian liver patient dataset

- **Effectifs :** 583 brutes; 570 après nettoyage; 570 étiquetées; 456/114 train/test.
- **Cible et classes :** Selector; 2 classes; 1:406 | 0:164; ratio max/min 2.476.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 13 répétitions supprimées; quatre valeurs A/G Ratio manquantes. Ratio de classes 2,476. Le statut est maintenant À revoir pour obliger la décision sur métriques et déséquilibre.
- **Action :** Rapporter balanced accuracy, macro-F1 et métriques par classe; comparer la sensibilité à la suppression des lignes.

### D7 - COVID-19 Effect on Liver Cancer Prediction

- **Effectifs :** 450 brutes; 450 après nettoyage; 450 étiquetées; 360/90 train/test.
- **Cible et classes :** Cancer; 2 classes; 1:310 | 0:140; ratio max/min 2.214.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 3 894 cellules manquantes à motif potentiellement structurel. Les colonnes du scan univarié à forte association sont exclues prudemment en sans_fuite; les imputers ajoutent maintenant des indicateurs. La validité métier des variables restantes reste à revoir.
- **Action :** Valider temporalité et rôle clinique des prédicteurs, puis comparer le modèle de variables conservatrices avec une variante documentée. Confirmer l'interprétation des absences structurelles.

### D8 - Early-stage diabetes risk prediction dataset

- **Effectifs :** 520 brutes; 520 après nettoyage; 520 étiquetées; 416/104 train/test.
- **Cible et classes :** class; 2 classes; 1:320 | 0:200; ratio max/min 1.600.
- **Split :** StratifiedGroupKFold(5), groupe=profil_predicteurs; statut de décision: À revoir.
- **Constat :** 269 lignes ont un profil prédicteur répété. Le split est maintenant groupé par profil et aucune signature X ne traverse train/test; les doublons ne sont pas supprimés.
- **Action :** Pour la CV, transmettre les groupes au StratifiedGroupKFold. Interpréter les résultats comme généralisation à des profils non vus.

### D9 - Diabetes prediction with the KNN algorithm

- **Effectifs :** 768 brutes; 768 après nettoyage; 768 étiquetées; 614/154 train/test.
- **Cible et classes :** Outcome; 2 classes; 0:500 | 1:268; ratio max/min 1.866.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** Les zéros de cinq mesures sont considérés comme manquants; Insulin a 374 valeurs sur 768 (environ 49%). Cette règle médicale est une hypothèse non confirmée par le dictionnaire.
- **Action :** Vérifier le code des zéros; rapporter les métriques de la classe minoritaire et contrôler le rôle des indicateurs de manque.

### D10 - Diabetes Dataset 2019

- **Effectifs :** 952 brutes; 321 après nettoyage; 320 étiquetées; 257/63 train/test.
- **Cible et classes :** Diabetic; 2 classes; 0:229 | 1:91; ratio max/min 2.516.
- **Split :** StratifiedGroupKFold(5), groupe=profil_predicteurs; statut de décision: À revoir.
- **Constat :** 952 vers 321 après nettoyage; 320 lignes ont une cible. L'audit trouve 19 profils prédicteurs répétés avec des cibles contradictoires (38 lignes). Le split est maintenant groupé par profil, sans supprimer ces cas.
- **Action :** Revoir les 38 lignes avec la source: ne pas corriger ni supprimer arbitrairement. Garder la ligne sans cible à part et documenter la décision de labels.

### D11 - Diabetic Retinopathy Debrecen Data Set

- **Effectifs :** 1151 brutes; 1146 après nettoyage; 1146 étiquetées; 916/230 train/test.
- **Cible et classes :** Class; 2 classes; 1:606 | 0:540; ratio max/min 1.122.
- **Split :** train_test_split(stratifie); statut de décision: OK.
- **Constat :** 1 146 observations après retrait de cinq répétitions; ratio 1,122, sans alerte majeure de balance.
- **Action :** Dataset adapté à un baseline; confirmer le sens de la cible et reporter une matrice de confusion.

### D12 - Chronic Kidney Dataset

- **Effectifs :** 400 brutes; 400 après nettoyage; 400 étiquetées; 320/80 train/test.
- **Cible et classes :** classification; 2 classes; 1:250 | 0:150; ratio max/min 1.667.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** id sépare quasi parfaitement CKD/notCKD et est exclu en sans_fuite. Le ratio de classes est 1,667; le statut est maintenant À revoir pour expliciter métriques et stratégie. Le mode fidèle conserve la fuite connue.
- **Action :** Utiliser sans_fuite pour évaluer. Ne jamais interpréter les scores fidèle_article comme preuve de généralisation.

### D13 - Chronic Kidney Disease

- **Effectifs :** 400 brutes; 400 après nettoyage; 400 étiquetées; 320/80 train/test.
- **Cible et classes :** Class; 2 classes; 1:250 | 0:150; ratio max/min 1.667.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 400 lignes; ratio 1,667; classe positive AUTO. La provenance du fichier new_model.csv et d'éventuels prétraitements antérieurs restent à confirmer.
- **Action :** Documenter l'origine, l'unité d'observation, la définition de cible et tout traitement effectué avant acquisition.

### D14 - Kidney Stone Dataset

- **Effectifs :** 90 brutes; 90 après nettoyage; 90 étiquetées; 72/18 train/test.
- **Cible et classes :** target; 2 classes; 0:45 | 1:45; ratio max/min 1.000.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 90 lignes seulement. Unnamed: 0 est exclue car elle suit l'ordre de classe; la cible positive est AUTO.
- **Action :** Ne pas réintroduire l'index; fixer la classe positive. Les métriques seront très incertaines avec 18 lignes de test.

### D15 - Skin Cancer MNIST: HAM10000

- **Effectifs :** 10015 brutes; 10015 après nettoyage; 10015 étiquetées; 8012/2003 train/test.
- **Cible et classes :** dx; 7 classes; 5:6705 | 4:1113 | 2:1099 | 1:514 | 0:327 | 6:142 | 3:115; ratio max/min 58.304.
- **Split :** StratifiedGroupKFold(5), groupe=lesion_id; statut de décision: À revoir.
- **Constat :** 10 015 images, sept classes, ratio 58,304; les lésions sont disjointes entre train/test. Le split image est groupé par lesion_id. Les quatre variables tabulaires se répètent entre lésions, ce qui est attendu; dx_type reste un proxy possible.
- **Action :** Séparer l'expérience image de la baseline tabulaire. Pour l'image, utiliser les pixels, CV groupée par lesion_id, macro-F1 et rappel par classe; ne pas fournir dx_type au modèle image sans justification.

### D16 - Skin Cancer

- **Effectifs :** 366 brutes; 366 après nettoyage; 366 étiquetées; 292/74 train/test.
- **Cible et classes :** class; 6 classes; 0:112 | 2:72 | 1:61 | 4:52 | 3:49 | 5:20; ratio max/min 5.600.
- **Split :** train_test_split(stratifie); statut de décision: À revoir.
- **Constat :** 366 lignes, six classes; classe minoritaire 20 cas, ratio 5,6. Huit âges sont manquants et un âge vaut zéro sans interprétation certaine.
- **Action :** Attendre une forte incertitude de la classe rare; utiliser métriques par classe et CV stratifiée répétée si les folds restent représentatifs.

## Conditions avant résultats définitifs

1. D10: revoir les 38 lignes dont les profils répétés ont des cibles contradictoires.
2. D5: confirmer la cible; D7: valider la temporalité et le sens métier des variables restantes.
3. D4: n'utiliser time que si sa disponibilité au moment de prédiction est démontrée.
4. D6/D12/D15/D16: annoncer les métriques adaptées et la stratégie face au déséquilibre.
5. D15: séparer expérience image et tabulaire; conserver les groupes lesion_id en CV.
6. Garder le mode fidèle séparé des résultats sans fuite; D12/id est une fuite connue.

**Conclusion :** les sorties sont utilisables pour commencer le modeling exploratoire. Les limites ci-dessus conditionnent toute comparaison ou interprétation finale.