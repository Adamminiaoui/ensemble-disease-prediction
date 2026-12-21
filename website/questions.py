"""The health checks: questions, units and result texts.

Each question: (dataset column, question, help, possible answers or (lowest, highest, unit, usual range))
A number with a fifth item, "optional", can stay empty.
The limits only stop typing mistakes. Usual ranges: adult reference values (NBME, NHS, WebMD).
Maximum heart rate: 85 to 100% of 220 minus age, computed in static/js/check.js.
The values sent to the model follow the coding of the original datasets.
"""

YES_NO = [("Yes", "yes"), ("No", "no")]
YES_NO_01 = [("Yes", 1), ("No", 0)]
GRADE = [("Absent", 0), ("Mild", 1), ("Moderate", 2), ("Strong", 3)]

# Answers that need no attention, when it is not simply "No"
FINE = {"chest pain type": [4], "resting ecg": [0], "ST slope": [1], "Sg": [1.02, 1.025], "Al": [0], "Su": [0], "Rbc": [1]}

DIABETES = [
    ("About you", [
        ("age", "How old are you?", "", (16, 120, "years", "")),      # the youngest patient of the data is 16
        ("gender", "What is your sex?", "", [("Female", "female"), ("Male", "male")]),
        ("obesity", "Do you live with obesity?", "A body mass index of 30 or more.", YES_NO),
    ]),
    ("The signs people notice first", [
        ("polyuria", "Do you urinate much more than usual?", "Doctors call it polyuria.", YES_NO),
        ("polydipsia", "Are you always thirsty?", "Doctors call it polydipsia.", YES_NO),
        ("polyphagia", "Are you hungry very often?", "Doctors call it polyphagia.", YES_NO),
        ("sudden_weight_loss", "Have you lost weight suddenly?", "", YES_NO),
        ("weakness", "Do you feel weak or tired?", "", YES_NO),
    ]),
    ("Your skin and eyes", [
        ("visual_blurring", "Is your vision blurry?", "", YES_NO),
        ("itching", "Does your skin itch?", "", YES_NO),
        ("delayed_healing", "Do your wounds heal slowly?", "", YES_NO),
        ("genital_thrush", "Do you have genital thrush?", "A common yeast infection.", YES_NO),
        ("alopecia", "Are you losing your hair?", "Doctors call it alopecia.", YES_NO),
    ]),
    ("Your muscles and mood", [
        ("partial_paresis", "Has one of your muscles lost strength?", "Doctors call it partial paresis.", YES_NO),
        ("muscle_stiffness", "Do your muscles feel stiff?", "", YES_NO),
        ("irritability", "Are you more irritable than usual?", "", YES_NO),
    ]),
]

HEART = [
    ("About you", [
        ("age", "Age", "", (1, 120, "years", "")),
        ("sex", "Sex", "", [("Female", 0), ("Male", 1)]),
        ("chest pain type", "Chest pain", "Typical angina comes with effort and goes away with rest.",
         [("Typical angina", 1), ("Atypical angina", 2), ("Other pain", 3), ("No pain", 4)]),
    ]),
    ("At rest", [
        ("resting bp s", "Resting blood pressure", "The higher of the two numbers.", (50, 280, "mm Hg", "90 to 120")),
        ("cholesterol", "Total cholesterol", "From your blood test. 1 g/L equals 100 mg/dL.", (50, 1000, "mg/dL", "125 to 200")),
        ("fasting blood sugar", "Is your fasting blood sugar above 120 mg/dL?", "That is 1.20 g/L.", YES_NO_01),
        ("resting ecg", "Resting ECG", "", [("Normal", 0), ("ST-T abnormality", 1), ("Left ventricle thickened", 2)]),
    ]),
    ("During the stress test", [
        ("max heart rate", "Maximum heart rate", "", (40, 230, "beats/min", "depends on age")),
        ("exercise angina", "Chest pain during effort?", "", YES_NO_01),
        ("oldpeak", "ST depression", "Written on your stress test report.", (-5, 10, "mm", "0 to 1")),
        ("ST slope", "Slope of the ST segment during effort", "", [("Upward", 1), ("Flat", 2), ("Downward", 3)]),
    ]),
]

KIDNEYS = [
    ("Blood pressure and urine", [
        ("Bp", "Blood pressure", "The lower of the two numbers.", (30, 200, "mm Hg", "60 to 80")),
        ("Htn", "Do you have high blood pressure?", "", YES_NO_01),
        ("Sg", "Urine specific gravity", "", [("1.005", 1.005), ("1.010", 1.01), ("1.015", 1.015), ("1.020", 1.02), ("1.025", 1.025)]),
        ("Al", "Albumin in urine", "From 0 (none) to 5 (very high).", [(str(k), k) for k in range(6)]),
        ("Su", "Sugar in urine", "From 0 (none) to 5 (very high).", [(str(k), k) for k in range(6)]),
        ("Rbc", "Red blood cells in urine", "", [("Normal", 1), ("Abnormal", 0)]),
    ]),
    ("Blood test", [
        ("Sc", "Creatinine", "Waste that healthy kidneys remove.", (0.1, 80, "mg/dL", "0.6 to 1.2")),
        ("Bu", "Urea", "Another waste filtered by the kidneys.", (1, 400, "mg/dL", "15 to 40")),
        ("Hemo", "Hemoglobin", "It carries oxygen in your blood.", (2, 25, "g/dL", "12 to 17.5")),
        ("Sod", "Sodium", "", (90, 190, "mEq/L", "135 to 145")),
        ("Pot", "Potassium", "", (1, 15, "mEq/L", "3.5 to 5")),
        ("Wbcc", "White blood cells", "", (500, 100000, "per mm³", "4,500 to 11,000")),
        ("Rbcc", "Red blood cells", "", (1, 10, "million/mm³", "3.5 to 5.9")),
    ]),
]

SKIN = [
    ("The patient", [
        ("age", "Age", "", (0, 120, "years", "")),
        ("family history", "Skin disease in the family?", "", YES_NO_01),
    ]),
    ("What you see", [
        ("erythema", "Redness", "", GRADE), ("scaling", "Scaling", "", GRADE),
        ("definite-borders", "Definite borders", "", GRADE), ("itching", "Itching", "", GRADE),
        ("koebner phenomenon", "Koebner phenomenon", "New lesions where the skin was injured.", GRADE),
        ("polygonal papules", "Polygonal papules", "", GRADE), ("follicular papules", "Follicular papules", "", GRADE),
        ("oral-mucosal involvement", "Mouth involvement", "", GRADE),
        ("knee elbow involvement", "Knees and elbows involved", "", GRADE),
        ("scalp involvement", "Scalp involved", "", GRADE),
    ]),
    ("Under the microscope, part one", [
        ("melanin incontinence", "Melanin incontinence", "", GRADE), ("eosinophils in the infiltrate", "Eosinophils in the infiltrate", "", GRADE[:3]),
        ("pnl infiltrate", "PNL infiltrate", "", GRADE), ("fibrosis of the papillary dermis", "Fibrosis of the papillary dermis", "", GRADE),
        ("exocytosis", "Exocytosis", "", GRADE), ("acanthosis", "Acanthosis", "", GRADE),
        ("hyperkeratosis", "Hyperkeratosis", "", GRADE), ("parakeratosis", "Parakeratosis", "", GRADE),
        ("clubbing of the rete ridges", "Clubbing of the rete ridges", "", GRADE),
        ("elongation of the rete ridges", "Elongation of the rete ridges", "", GRADE),
        ("thinning of the suprapapillary epidermis", "Thinning of the suprapapillary epidermis", "", GRADE),
    ]),
    ("Under the microscope, part two", [
        ("spongiform pustule", "Spongiform pustule", "", GRADE), ("munro microabcess", "Munro microabscess", "", GRADE),
        ("focal hypergranulosis", "Focal hypergranulosis", "", GRADE),
        ("disappearance of the granular layer", "Disappearance of the granular layer", "", GRADE),
        ("vacuolisation and damage of the basal layer", "Vacuolisation and damage of the basal layer", "", GRADE),
        ("spongiosis", "Spongiosis", "", GRADE), ("saw-tooth appearance of retes", "Saw-tooth appearance of retes", "", GRADE),
        ("follicular horn plug", "Follicular horn plug", "", GRADE),
        ("perifollicular parakeratosis", "Perifollicular parakeratosis", "", GRADE),
        ("inflammatory monoluclear infiltrate", "Inflammatory mononuclear infiltrate", "", GRADE),
        ("band-like infiltrate", "Band-like infiltrate", "", GRADE),
    ]),
]

MONTHS = "January February March April May June July August September October November December".split()

LIVER = [
    ("The patient", [
        ("Prev_known_cirrhosis", "Was cirrhosis already known?", "", [("Yes", "y"), ("No", "n")]),
        ("Age", "Age", "", (18, 120, "years", "")),
        ("Gender", "Sex", "", [("Female", "f"), ("Male", "m")]),
        ("PS", "Performance status", "From 0 (fully active) to 4 (in bed all day).", [(str(k), k) for k in range(5)]),
    ]),
    ("The tumor", [
        ("Mode_Presentation", "How was it found?", "", [("On a follow-up scan", "surveillance"), ("By chance", "incidental"), ("Because of symptoms", "symptomatic")]),
        ("Size", "Tumor diameter", "Leave it empty if you don’t know.", (1, 400, "mm", "", "optional")),
        ("Month", "Month of referral", "", [(name[:3], k) for k, name in enumerate(MONTHS, 1)]),
        ("Year", "Referred during the first COVID-19 year?", "From March 2020 to February 2021.", [("Yes", "pandemic"), ("No", "prepandemic")]),
    ]),
]

CHECKS = {
    "diabetes": {
        "id": "D08", "name": "Diabetes", "organ": "drop", "steps": DIABETES,
        "title": "Check for diabetes", "need": "16 quick questions. No test results needed.",
        "yes": "Your answers look like those of people ill with diabetes.", "no": "Good news! Your answers look like those of people without diabetes.",
        "some": "Some of your answers look like those of people ill with diabetes.", "signs": "signs of diabetes",
        "names": ["no diabetes", "diabetes"], "advice": "See a doctor soon. A simple blood test can confirm it.", "ask": "Ask a doctor. A simple blood test will give you a clear answer.",
    },
    "heart": {
        "id": "D01", "name": "Heart", "organ": "heart", "steps": HEART,
        "title": "Check your heart", "need": "Have your blood test, ECG and stress test results with you.",
        "yes": "Your values look like those of people ill with heart disease.", "no": "Good news! Your values look like those of people without heart disease.",
        "some": "Some of your values look like those of people ill with heart disease.", "signs": "signs of heart disease",
        "names": ["no heart disease", "heart disease"], "advice": "See a doctor or a cardiologist soon. Take this page with you.", "ask": "Ask a doctor or a cardiologist, and show them this page.",
    },
    "kidneys": {
        "id": "D13", "name": "Kidneys", "organ": "kidneys", "steps": KIDNEYS,
        "title": "Check your kidneys", "need": "Have your latest blood and urine results with you.",
        "yes": "Your values look like those of people ill with chronic kidney disease.", "no": "Good news! Your values look like those of people without kidney disease.",
        "some": "Some of your values look like those of people ill with chronic kidney disease.", "signs": "signs of kidney disease",
        "names": ["no kidney disease", "chronic kidney disease"], "advice": "See a doctor soon. Take this page with you.", "ask": "Ask a doctor, and show them this page.",
    },
    "skin": {
        "id": "D16", "name": "Skin", "organ": "skin", "steps": SKIN,
        "match": "All six diseases", "title": "Compare skin diseases", "need": "For doctors. 34 observations, 22 of them under the microscope.",
        "names": ["psoriasis", "seborrheic dermatitis", "lichen planus", "pityriasis rosea", "chronic dermatitis", "pityriasis rubra pilaris"],
        "advice": "This check only knows six skin diseases. Any other disease would still get one of these six names.",
    },
    # D07: every patient has a liver cancer. Cancer = y: hepatocellular carcinoma, n: bile duct cancer (139 of 140 have an ICC stage).
    # Without known cirrhosis, all the patients of the dataset have HCC, so the model answers HCC for them.
    "liver": {
        "id": "D07", "name": "Liver", "organ": "liver", "steps": LIVER,
        "match": "Both cancers", "title": "Compare two liver cancers",
        "need": "For doctors. 8 facts about a patient with a liver cancer.",
        "names": ["bile duct cancer (ICC)", "hepatocellular carcinoma (HCC)"],
        "advice": "This check only compares two liver cancers. It can’t say that there is no cancer. A scan or a biopsy decides.",
    },
}
