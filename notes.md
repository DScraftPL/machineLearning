### Lab 1

W Labie 1 są informacje, które nie zabardzo coś wnoszą. 
Operacje na tablicach, pandas. Matplotlib jest przydatny do kopiuj wklej, bo wykresy

plt.plot(X) - liniowy
plt.scatter(X,y) - punktowy
plt.hist(X) - histogram

df = df.drop_duplicates() - usuwanie duplikatow
df.isna().sum() - braki

### Lab 2

Analiza danych, zmienne albo numeryczne albo kategoryczne. 
Numeryczne to liczby, wymagają skalowania
Kategoryczne to wartości dyskretne (skończone zakresy), wymagają enkodowania. 

Wyznacza się średnią, medianę, min, max, kwartyle, wariancję, odchylenie standardowe. 

Sprawdzamy zbiór pod kątem braków (isna()), duplikatów (duplicated()), niespójności (błędny zakres danych, zbyt duża wartość, wartość nie ze słownika), wartości odstających itd. 

Braki można wypełnić poprzez usunięcie (dropna()), uzupełnianie wartością (mediana/średnia/dominanta)

Kodowanie poprzez LabelEncoding (LaberEncoder()) albo OneHotEncoding (pd.get_dummies(df, columns=[]) albo OneHotEncoder())

Skalowanie danych przez MinMax (0-1 według min i max) albo Standardyzacja (średnia = 0, odchylenie = 1)

IQR pozwala wykryć odstające cechy, IQR = Q3 - Q1, upper = Q3 + 1.5 * IQR, lower = Q1 - 1.5 * IQR. 

Korelacja ma znaczenie, silnie skorelowane cechy mogą wymagać usuwania, negatywnie też nie. (corr())

Podział danych (train_test_split(X,y, test_size=0.2, stratify=y))

Cechy numeryczne: df.select_dtypes(include=np.number).corr()

Wybierz k=5 najlepszych cech

selector = SelectKBest(score_func=f_classif, k=5)
X_selected = selector.fit_transform(X, y)
selected_features = X.columns[selector.get_support()]

### Lab 3

Tworzenie nowych cech za pomocą pd.cut(df, bins=[], labels=[]) bins to przedziały, labels to etykiety. Numeryczna na kategorie

NLP

Tokenizacja - podział tekstu na fragmenty
Stemming - redukcja słów do rdzenia
Lematyzacja - redukowanie słów do podstawowego znaczenia
Usuwanie stop-słów - wyznaczenie słów do ignorowania

nltk

.apply(word_tokenize)

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

stemmer.stem(word) for word in x 
lemmatizer.lemmatize(word) for word in x

stop_words = set(stopwords.words('english'))

word for word in x if word.lower not in stop_words - filtorwanie

Obrazy

Histogram kolorów - czy jasność/rozkład jest ok
Wykrywanie gałęzi - wykrywanie obiektów, segmentacja obrazów

cv2

image = cv2.imread("dog.jpg")

plt.imshow(image)

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
plt.hist(gray.ravel(), bins=256)

Szeregi czasowe

zmiana w czasie, wyodrębnianie cech: średnia, wariacncja, skośność, kurtoza, kwantyle

średnia krocząca to średnia dla okna: .rolling(window=10).mean()

dekompozycja

decomposition = seasonal_decompose(df, model='additive', period=10)

trend - kierunek zmian wartości w czasie decomposition.trend
sezonowość - regularnie powtarzające się wzorce/cykle występujące w określonych odstępach czasu decomposition.seasonal
reszty - losowe wahania i zakłócenia decomposition.resid

Transformata 

PCA - najpierw standaryzacja, potem PCA 

std = StandardScaler()
pca = PCA(n_components=2)

X_std = std.fit_transform(X)
X_pca = pca.fit_transform(X_std)

z pca możemy wyciągnąć pca.explained_variance_ratio_ - udział wyjaśnionej wariancji 

### Lab 4

Nadzorowane - znamy etykiety: klasyfikacja, regresja

Nienadzorowane - dane bez etykiet: klasteryzacja, asocjacja

Pół nadzorowane - dane mają etykiety, ale niewiele, reszta nie ma

Przez wzmacnianie - agent zdobywa wiedzę poprzez interakcje, źle robi to kara, dobrze robi to nagroda

Regresja logistyczna - klasyfikacja binarna

TP - True Positive - poprawnie wykryte przypadki pozytywne
FP - False Positive - przypadki, które powinny być sklasyfikowane jako negatywne, a sklasyfikowano jako pozytywne
FN - False Negative - przypadki, które powinny być sklasysfikowane jako pozytywne, ale są negatywne
TN - True Negative - poprawnie wykryte przypadki negatywne

Accuracy - poprawnie / wszystkie
Precision
Recall 
F1

Krzywa ROC - jakość modelu graficznie, zależność czułości, a odsetkiem pozytywnych klasyfikacji
Pole pod krzywą ROC (AUC), im wyższe tym lepsza zdolność do odróżniania negatywu od pozytywu. AUC = 0.5, model jest losowy 

### Lab 5

kNN, drzewo decyzyjne, SVC - klasyfikacje wieloklasowe
jest też regresja logistyczna wieloklasowa

Walidacja krzyżowa (GridSearchCV) metoda oceny jakości, sprawdzenie działania, czy na różnych fragmentach model sobie dobrze radzi. k-1 danych, reszta wykorzystywana do testowania
Pozwala też wybrać parametry, GridSearch polega na sprawdzeniu kombinacji parametrów, dobór tych, które osiągają najlepsze wyniki. 

KNeighborsClassifier(
n_neighbors=5
)

DecisionTreeClassifier(
random_state=42
)

RandomForestClassifier(
n_estimators=100,
random_state=42
)

SVC(
probability=True,
random_state=42
)

LogisticRegression(
multi_class="multinomial", # <- to moze nie dzialac
solver="lbfgs",
max_iter=1000
)

kfold = StratifiedKFold(
n_splits=5,
shuffle=True,
random_state=42
)

cross_val_score(
regression_logistic_model,
X_scaled,
y,
cv=kfold,
scoring="accuracy"
)