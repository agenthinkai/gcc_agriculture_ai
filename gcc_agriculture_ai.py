"""
GCC AGRICULTURE & FOOD SECURITY AI — 10 Model Mega Batch
AgenThink | Kuwait City
Models:
 1. Crop Yield Prediction (regression)
 2. Food Import Dependency Risk (classification)
 3. Greenhouse Energy Optimization (regression)
 4. Water Use Efficiency (regression)
 5. Food Price Inflation (regression)
 6. Livestock Health Risk (classification)
 7. Desert Soil Quality Index (regression)
 8. Food Waste Prediction (regression)
 9. Aquaculture Output (regression)
10. Vertical Farm ROI (regression)
"""
import numpy as np, pandas as pd, matplotlib, warnings, json, os, joblib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.gridspec as gridspec
from sklearn.ensemble import (RandomForestRegressor, RandomForestClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier,
    ExtraTreesRegressor, ExtraTreesClassifier)
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score
warnings.filterwarnings('ignore'); np.random.seed(42)

OUT="/home/claude/gcc_agriculture_ai"; os.makedirs(OUT,exist_ok=True)
DARK="#0A0E1A"; GOLD="#C9A84C"; TEAL="#2DD4BF"; GREEN="#34D399"
RED="#F87171"; BLUE="#60A5FA"; PURPLE="#A78BFA"; WHITE="#F9FAFB"
ORANGE="#FB923C"; CYAN="#67E8F9"

print("="*65+"\n  GCC AGRICULTURE & FOOD SECURITY AI\n  AgenThink | Kuwait City\n"+"="*65)

def automl_reg(X_tr,y_tr,name):
    cands={"RandomForest":RandomForestRegressor(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "GradientBoosting":GradientBoostingRegressor(n_estimators=80,max_depth=4,learning_rate=0.1,random_state=42),
           "ExtraTrees":ExtraTreesRegressor(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "Ridge":Ridge(alpha=10.0),"DecisionTree":DecisionTreeRegressor(max_depth=8,random_state=42)}
    best_name,best_model,best_sc="RF",None,-np.inf; all_sc={}
    for n,m in cands.items():
        try:
            sc=float(cross_val_score(m,X_tr,y_tr,cv=3,scoring="r2",n_jobs=-1).mean())
            all_sc[n]=round(sc,4)
            if sc>best_sc: best_sc,best_name,best_model=sc,n,m
        except: pass
    if best_model is None: best_model=RandomForestRegressor(n_estimators=80,random_state=42,n_jobs=-1)
    best_model.fit(X_tr,y_tr); print(f"  [{name}] best={best_name} CV-R²={best_sc:.3f}")
    return best_model,best_name,float(best_sc),all_sc

def automl_clf(X_tr,y_tr,name):
    cands={"RandomForest":RandomForestClassifier(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "GradientBoosting":GradientBoostingClassifier(n_estimators=80,max_depth=4,learning_rate=0.1,random_state=42),
           "ExtraTrees":ExtraTreesClassifier(n_estimators=80,max_depth=10,random_state=42,n_jobs=-1),
           "LogisticRegression":LogisticRegression(max_iter=300,random_state=42),
           "DecisionTree":DecisionTreeClassifier(max_depth=8,random_state=42)}
    best_name,best_model,best_sc="RF",None,-np.inf; all_sc={}
    for n,m in cands.items():
        try:
            sc=float(cross_val_score(m,X_tr,y_tr,cv=3,scoring="accuracy",n_jobs=-1).mean())
            all_sc[n]=round(sc,4)
            if sc>best_sc: best_sc,best_name,best_model=sc,n,m
        except: pass
    if best_model is None: best_model=RandomForestClassifier(n_estimators=80,random_state=42,n_jobs=-1)
    best_model.fit(X_tr,y_tr); print(f"  [{name}] best={best_name} CV-Acc={best_sc:.3f}")
    return best_model,best_name,float(best_sc),all_sc

def feat_imp(model,features):
    try: imp=model.feature_importances_
    except:
        try: imp=np.abs(model.coef_).flatten(); imp=imp/(imp.sum()+1e-9)
        except: return {}
    return dict(zip(features,np.round(imp.tolist(),4)))

results={}; models={}; N=12000

# 1. Crop Yield Prediction
print("\n[1/10] Crop Yield Prediction")
crops=["Tomato","Cucumber","Pepper","Lettuce","Herbs","Dates","Wheat","Barley"]
le1=LabelEncoder().fit(crops)
df1=pd.DataFrame({"crop":np.random.choice(crops,N,p=[0.20,0.15,0.12,0.12,0.10,0.15,0.10,0.06]),
    "greenhouse":np.random.binomial(1,0.70,N),"area_sqm":np.random.lognormal(5,1,N).clip(10,10000),
    "temperature_c":np.random.choice([22,26,30,35,40,44,46],N),"humidity_pct":np.random.uniform(30,90,N),
    "co2_ppm":np.random.normal(800,200,N).clip(400,1500),"light_hours":np.random.uniform(8,18,N),
    "water_liters_sqm":np.random.lognormal(3,0.6,N).clip(2,200),
    "fertilizer_kg_sqm":np.random.lognormal(0.5,0.6,N).clip(0.1,10),
    "soil_ec":np.random.normal(2.5,0.8,N).clip(0.5,6),"soil_ph":np.random.normal(6.8,0.8,N).clip(5,9),
    "pest_pressure":np.random.choice([1,2,3,4,5],N),"days_to_harvest":np.random.randint(20,200,N),
    "seed_quality":np.random.choice([1,2,3,4,5],N),"sandstorm_days":np.random.poisson(3,N).clip(0,20),
    "worker_skill":np.random.choice([1,2,3,4,5],N),"irrigation_type":np.random.choice([1,2,3],N),
    "season":np.random.choice([1,2,3,4],N),"subsidy_received":np.random.binomial(1,0.45,N),
    "automation_level":np.random.choice([1,2,3,4,5],N)})
df1["crop_enc"]=le1.transform(df1["crop"])
df1["yield_kg_sqm"]=(df1["greenhouse"]*3+df1["seed_quality"]*0.5+df1["light_hours"]*0.15
    +df1["co2_ppm"]/500-df1["pest_pressure"]*0.3-df1["sandstorm_days"]*0.1
    +(44-df1["temperature_c"].clip(0,44))*0.05+df1["automation_level"]*0.3
    +np.random.normal(2,0.5,N)).clip(0.1,15)
feats1=["crop_enc","greenhouse","area_sqm","temperature_c","humidity_pct","co2_ppm","light_hours",
        "water_liters_sqm","fertilizer_kg_sqm","soil_ec","soil_ph","pest_pressure",
        "seed_quality","sandstorm_days","worker_skill","irrigation_type","season",
        "subsidy_received","automation_level"]
X1,y1=df1[feats1].fillna(0),df1["yield_kg_sqm"]
X1tr,X1te,y1tr,y1te=train_test_split(X1,y1,test_size=0.2,random_state=42)
m1,m1n,m1cv,m1a=automl_reg(X1tr,y1tr,"Crop Yield"); y1p=m1.predict(X1te)
results["crop_yield"]={"type":"regression","task":"Crop Yield Prediction","best_algo":m1n,
    "cv_r2":m1cv,"test_r2":round(float(r2_score(y1te,y1p)),4),"test_mae":round(float(mean_absolute_error(y1te,y1p)),4),
    "all_scores":m1a,"features":feats1,"feature_importance":feat_imp(m1,feats1),
    "gcc_note":"95% of GCC food is imported — greenhouse tech critical for food security"}
models["crop_yield"]=m1

# 2. Food Import Dependency Risk
print("\n[2/10] Food Import Dependency Risk")
df2=pd.DataFrame({"oil_price_usd":np.random.uniform(30,130,N),"food_import_pct":np.random.beta(7,2,N),
    "strategic_reserve_months":np.random.uniform(1,12,N),"local_production_pct":np.random.beta(1,8,N),
    "shipping_disruption":np.random.binomial(1,0.12,N),"geopolitical_risk":np.random.uniform(1,10,N),
    "gcc_gdp_growth":np.random.normal(3,2,N).clip(-3,8),"currency_reserve_busd":np.random.lognormal(4,1,N).clip(10,800),
    "supplier_diversity":np.random.randint(3,25,N),"water_availability":np.random.beta(2,6,N),
    "arable_land_pct":np.random.beta(1,15,N),"population_growth":np.random.normal(2.5,1,N).clip(-1,6),
    "food_waste_pct":np.random.beta(3,5,N),"climate_shock":np.random.binomial(1,0.08,N),
    "wheat_price_usd":np.random.lognormal(5.5,0.4,N).clip(150,600),
    "rice_price_usd":np.random.lognormal(5.2,0.3,N).clip(300,800),
    "meat_price_usd":np.random.lognormal(6.5,0.4,N).clip(2000,8000),
    "inflation_global":np.random.normal(3.5,2,N).clip(0,12),
    "port_capacity_util":np.random.beta(6,2,N),"halal_cert_avail":np.random.beta(5,2,N)})
risk_sc=(df2["food_import_pct"]*3+(df2["strategic_reserve_months"]<3).astype(int)*2
    +df2["geopolitical_risk"]/10*2+df2["shipping_disruption"]*2+df2["climate_shock"]*1.5
    +(df2["supplier_diversity"]<5).astype(int)*1+(df2["oil_price_usd"]<50).astype(int)*1
    +np.random.exponential(0.3,N))
df2["high_risk"]=(risk_sc>=risk_sc.quantile(0.72)).astype(int)
feats2=["oil_price_usd","food_import_pct","strategic_reserve_months","local_production_pct",
        "shipping_disruption","geopolitical_risk","gcc_gdp_growth","currency_reserve_busd",
        "supplier_diversity","water_availability","arable_land_pct","population_growth",
        "food_waste_pct","climate_shock","wheat_price_usd","rice_price_usd",
        "meat_price_usd","inflation_global","port_capacity_util","halal_cert_avail"]
X2,y2=df2[feats2].fillna(0),df2["high_risk"]
X2tr,X2te,y2tr,y2te=train_test_split(X2,y2,test_size=0.2,random_state=42)
m2,m2n,m2cv,m2a=automl_clf(X2tr,y2tr,"Food Import Risk"); y2p=m2.predict(X2te)
results["food_import_risk"]={"type":"classification","task":"Food Import Dependency Risk","best_algo":m2n,
    "cv_acc":m2cv,"test_acc":round(float(accuracy_score(y2te,y2p)),4),
    "all_scores":m2a,"features":feats2,"feature_importance":feat_imp(m2,feats2),
    "classes":["Manageable","High Risk"],
    "gcc_note":"Kuwait imports 95% of food — strategic reserves & halal cert as risk factors"}
models["food_import_risk"]=m2

# 3. Greenhouse Energy Optimization
print("\n[3/10] Greenhouse Energy Optimization")
df3=pd.DataFrame({"area_sqm":np.random.lognormal(5,1,N).clip(100,50000),
    "crop_type_enc":np.random.randint(0,8,N),"target_temp_c":np.random.uniform(18,28,N),
    "outside_temp_c":np.random.choice([18,22,28,35,40,44,46],N),
    "solar_radiation":np.random.uniform(200,900,N),"humidity_target":np.random.uniform(50,85,N),
    "co2_injection":np.random.binomial(1,0.55,N),"lighting_type":np.random.choice([1,2,3],N),
    "insulation_grade":np.random.choice([1,2,3,4,5],N),"cooling_system":np.random.choice([1,2,3],N),
    "ventilation_auto":np.random.binomial(1,0.60,N),"has_solar_panels":np.random.binomial(1,0.18,N),
    "smart_controls":np.random.binomial(1,0.35,N),"water_recycle":np.random.binomial(1,0.50,N),
    "season":np.random.choice([1,2,3,4],N),"sandstorm_freq":np.random.poisson(2,N).clip(0,15),
    "electricity_tariff":np.random.uniform(0.01,0.05,N),"worker_count":np.random.poisson(8,N).clip(1,50),
    "automation_level":np.random.choice([1,2,3,4,5],N),"age_years":np.random.exponential(5,N).clip(0,20)})
df3["energy_kwh_sqm_mo"]=(8+(df3["outside_temp_c"]-df3["target_temp_c"]).clip(0)*0.9
    +df3["co2_injection"]*1.5-df3["insulation_grade"]*0.8-df3["has_solar_panels"]*2.5
    -df3["smart_controls"]*1.2+df3["sandstorm_freq"]*0.3+np.random.normal(0,1,N)).clip(3,45)
feats3=["area_sqm","crop_type_enc","target_temp_c","outside_temp_c","solar_radiation",
        "humidity_target","co2_injection","lighting_type","insulation_grade","cooling_system",
        "ventilation_auto","has_solar_panels","smart_controls","water_recycle","season",
        "sandstorm_freq","electricity_tariff","automation_level","age_years"]
X3,y3=df3[feats3].fillna(0),df3["energy_kwh_sqm_mo"]
X3tr,X3te,y3tr,y3te=train_test_split(X3,y3,test_size=0.2,random_state=42)
m3,m3n,m3cv,m3a=automl_reg(X3tr,y3tr,"Greenhouse Energy"); y3p=m3.predict(X3te)
results["greenhouse_energy"]={"type":"regression","task":"Greenhouse Energy Optimization","best_algo":m3n,
    "cv_r2":m3cv,"test_r2":round(float(r2_score(y3te,y3p)),4),"test_mae":round(float(mean_absolute_error(y3te,y3p)),4),
    "all_scores":m3a,"features":feats3,"feature_importance":feat_imp(m3,feats3),
    "gcc_note":"GCC greenhouse cooling accounts for 60-70% of operating cost in summer"}
models["greenhouse_energy"]=m3

# 4. Water Use Efficiency
print("\n[4/10] Water Use Efficiency")
df4=pd.DataFrame({"crop_enc":np.random.randint(0,8,N),"irrigation_type":np.random.choice([1,2,3,4],N,p=[0.10,0.35,0.40,0.15]),
    "area_sqm":np.random.lognormal(5,1,N).clip(10,10000),"soil_type":np.random.choice([1,2,3,4],N),
    "temperature_c":np.random.choice([22,28,35,40,44,46],N),"humidity_pct":np.random.uniform(20,80,N),
    "wind_speed":np.random.exponential(4,N).clip(0,20),"solar_rad":np.random.uniform(200,850,N),
    "water_salinity":np.random.lognormal(1.5,0.8,N).clip(0.5,15),"treated_wastewater":np.random.beta(2,5,N),
    "desalinated_pct":np.random.beta(5,2,N),"mulching":np.random.binomial(1,0.40,N),
    "greenhouse_cover":np.random.binomial(1,0.55,N),"sensor_monitoring":np.random.binomial(1,0.35,N),
    "water_tariff":np.random.uniform(0,0.5,N),"season":np.random.choice([1,2,3,4],N),
    "farmer_experience":np.random.exponential(8,N).clip(0,40),"govt_subsidy":np.random.binomial(1,0.50,N),
    "aquifer_depth":np.random.normal(200,80,N).clip(50,500),"recycling_rate":np.random.beta(2,5,N)})
df4["water_use_efficiency"]=(0.85-df4["irrigation_type"]/10+df4["mulching"]*0.08
    +df4["greenhouse_cover"]*0.06+df4["sensor_monitoring"]*0.05
    -(df4["water_salinity"]/10)*0.05+df4["treated_wastewater"]*0.04
    +np.random.normal(0,0.03,N)).clip(0.15,0.98)
feats4=["crop_enc","irrigation_type","area_sqm","soil_type","temperature_c","humidity_pct",
        "wind_speed","solar_rad","water_salinity","treated_wastewater","desalinated_pct",
        "mulching","greenhouse_cover","sensor_monitoring","water_tariff","season",
        "farmer_experience","govt_subsidy","aquifer_depth","recycling_rate"]
X4,y4=df4[feats4].fillna(0),df4["water_use_efficiency"]
X4tr,X4te,y4tr,y4te=train_test_split(X4,y4,test_size=0.2,random_state=42)
m4,m4n,m4cv,m4a=automl_reg(X4tr,y4tr,"Water Efficiency"); y4p=m4.predict(X4te)
results["water_efficiency"]={"type":"regression","task":"Water Use Efficiency","best_algo":m4n,
    "cv_r2":m4cv,"test_r2":round(float(r2_score(y4te,y4p)),4),"test_mae":round(float(mean_absolute_error(y4te,y4p)),4),
    "all_scores":m4a,"features":feats4,"feature_importance":feat_imp(m4,feats4),
    "gcc_note":"Kuwait has near-zero freshwater — drip irrigation & treated wastewater critical"}
models["water_efficiency"]=m4

# 5. Food Price Inflation
print("\n[5/10] Food Price Inflation")
df5=pd.DataFrame({"month":np.random.randint(1,13,N),"year":np.random.randint(2015,2026,N),
    "oil_price_usd":np.random.uniform(30,130,N),"usd_kwd":np.random.normal(0.307,0.005,N).clip(0.29,0.32),
    "global_food_idx":np.random.normal(120,25,N).clip(70,200),
    "wheat_price":np.random.lognormal(5.5,0.4,N).clip(150,600),
    "shipping_cost_idx":np.random.lognormal(5,0.5,N).clip(50,500),
    "is_ramadan":np.random.binomial(1,0.08,N),"is_eid":np.random.binomial(1,0.04,N),
    "import_disruption":np.random.binomial(1,0.06,N),"local_supply_pct":np.random.beta(1,8,N),
    "gcc_inflation":np.random.normal(3,1.5,N).clip(0,10),
    "population_growth":np.random.normal(2.5,1,N).clip(-1,6),
    "subsidy_level":np.random.beta(4,3,N),"forex_reserves":np.random.lognormal(4,1,N).clip(10,500),
    "consumer_confidence":np.random.normal(100,15,N).clip(60,140),
    "prev_month_inflation":np.random.normal(3,1.5,N).clip(0,10),
    "climate_shock":np.random.binomial(1,0.05,N),"halal_premium":np.random.uniform(0.05,0.25,N),
    "cold_chain_cost":np.random.lognormal(3,0.5,N).clip(5,100)})
df5["food_inflation_pct"]=(df5["prev_month_inflation"]*0.5+df5["global_food_idx"]/40
    +df5["is_ramadan"]*1.5+df5["import_disruption"]*2+df5["shipping_cost_idx"]/100
    -df5["subsidy_level"]*2+df5["climate_shock"]*1.5+np.random.normal(0,0.5,N)).clip(0,15)
feats5=["month","year","oil_price_usd","usd_kwd","global_food_idx","wheat_price","shipping_cost_idx",
        "is_ramadan","is_eid","import_disruption","local_supply_pct","gcc_inflation","population_growth",
        "subsidy_level","forex_reserves","consumer_confidence","prev_month_inflation",
        "climate_shock","halal_premium","cold_chain_cost"]
X5,y5=df5[feats5].fillna(0),df5["food_inflation_pct"]
X5tr,X5te,y5tr,y5te=train_test_split(X5,y5,test_size=0.2,random_state=42)
m5,m5n,m5cv,m5a=automl_reg(X5tr,y5tr,"Food Price Inflation"); y5p=m5.predict(X5te)
results["food_inflation"]={"type":"regression","task":"Food Price Inflation Forecasting","best_algo":m5n,
    "cv_r2":m5cv,"test_r2":round(float(r2_score(y5te,y5p)),4),"test_mae":round(float(mean_absolute_error(y5te,y5p)),4),
    "all_scores":m5a,"features":feats5,"feature_importance":feat_imp(m5,feats5),
    "gcc_note":"Ramadan drives 1.5% food price spike — halal premium adds 5-25% to imports"}
models["food_inflation"]=m5

# 6. Livestock Health Risk
print("\n[6/10] Livestock Health Risk")
animal_types=["Sheep","Goat","Camel","Cattle","Poultry","Fish"]
le6=LabelEncoder().fit(animal_types)
df6=pd.DataFrame({"animal_type":np.random.choice(animal_types,N,p=[0.28,0.22,0.10,0.15,0.18,0.07]),
    "herd_size":np.random.lognormal(3,1.2,N).clip(1,5000),"age_months":np.random.randint(1,120,N),
    "temperature_c":np.random.choice([22,28,35,40,44,46],N),"humidity_pct":np.random.uniform(20,80,N),
    "water_quality":np.random.choice([1,2,3,4,5],N),"feed_quality":np.random.choice([1,2,3,4,5],N),
    "vaccination_current":np.random.binomial(1,0.72,N),"vet_visits_yr":np.random.poisson(3,N).clip(0,12),
    "crowding_idx":np.random.beta(3,3,N),"sandstorm_exposure":np.random.poisson(4,N).clip(0,20),
    "import_origin":np.random.choice([1,2,3,4,5],N),"quarantine_days":np.random.randint(0,21,N),
    "housing_quality":np.random.choice([1,2,3,4,5],N),"prev_disease_hx":np.random.binomial(1,0.15,N),
    "antibiotic_use":np.random.poisson(1.5,N).clip(0,8),"stress_score":np.random.choice([1,2,3,4,5],N),
    "nutrition_score":np.random.choice([1,2,3,4,5],N),"is_imported":np.random.binomial(1,0.55,N),
    "ramadan_season":np.random.binomial(1,0.08,N)})
df6["animal_enc"]=le6.transform(df6["animal_type"])
disease_risk=((df6["temperature_c"]>42).astype(int)*2+df6["crowding_idx"]*2
    +(df6["vaccination_current"]==0).astype(int)*2+df6["prev_disease_hx"]*2
    +df6["sandstorm_exposure"]*0.1+(df6["water_quality"]<2).astype(int)*1.5
    +df6["is_imported"]*0.5+np.random.exponential(0.4,N))
df6["disease_outbreak"]=(disease_risk>=disease_risk.quantile(0.78)).astype(int)
feats6=["animal_enc","herd_size","age_months","temperature_c","humidity_pct","water_quality",
        "feed_quality","vaccination_current","vet_visits_yr","crowding_idx","sandstorm_exposure",
        "import_origin","quarantine_days","housing_quality","prev_disease_hx","antibiotic_use",
        "stress_score","nutrition_score","is_imported","ramadan_season"]
X6,y6=df6[feats6].fillna(0),df6["disease_outbreak"]
X6tr,X6te,y6tr,y6te=train_test_split(X6,y6,test_size=0.2,random_state=42)
m6,m6n,m6cv,m6a=automl_clf(X6tr,y6tr,"Livestock Health"); y6p=m6.predict(X6te)
results["livestock_health"]={"type":"classification","task":"Livestock Health Risk","best_algo":m6n,
    "cv_acc":m6cv,"test_acc":round(float(accuracy_score(y6te,y6p)),4),
    "all_scores":m6a,"features":feats6,"feature_importance":feat_imp(m6,feats6),
    "gcc_note":"Eid Al-Adha demand surge & extreme heat are critical GCC livestock risk factors"}
models["livestock_health"]=m6

# 7. Desert Soil Quality Index
print("\n[7/10] Desert Soil Quality Index")
df7=pd.DataFrame({"region":np.random.choice([1,2,3,4,5,6],N),"depth_cm":np.random.randint(0,100,N),
    "sand_pct":np.random.beta(7,2,N),"silt_pct":np.random.beta(2,7,N),"clay_pct":np.random.beta(1,8,N),
    "organic_matter_pct":np.random.beta(1,15,N),"ph":np.random.normal(7.8,0.8,N).clip(5.5,9.5),
    "ec_ds_m":np.random.lognormal(0.5,0.8,N).clip(0.1,15),"nitrogen_ppm":np.random.exponential(30,N).clip(1,200),
    "phosphorus_ppm":np.random.exponential(15,N).clip(1,100),"potassium_ppm":np.random.exponential(80,N).clip(10,500),
    "calcium_ppm":np.random.lognormal(5,0.6,N).clip(100,3000),"gypsum_pct":np.random.beta(2,8,N),
    "heavy_metals_idx":np.random.beta(1,10,N),"water_holding":np.random.beta(2,6,N),
    "microbial_activity":np.random.beta(2,7,N),"amendments_applied":np.random.binomial(1,0.35,N),
    "years_cultivated":np.random.exponential(5,N).clip(0,30),"rainfall_mm_yr":np.random.exponential(100,N).clip(10,400),
    "irrigation_history":np.random.choice([1,2,3],N)})
df7["soil_quality_idx"]=(df7["organic_matter_pct"]*30+df7["microbial_activity"]*20
    +df7["water_holding"]*15+df7["nitrogen_ppm"]/10-df7["ec_ds_m"]*3
    -(df7["ph"]-7).abs()*3-df7["heavy_metals_idx"]*10+df7["amendments_applied"]*5
    +np.random.normal(30,5,N)).clip(5,95)
feats7=["region","depth_cm","sand_pct","silt_pct","clay_pct","organic_matter_pct","ph",
        "ec_ds_m","nitrogen_ppm","phosphorus_ppm","potassium_ppm","calcium_ppm","gypsum_pct",
        "heavy_metals_idx","water_holding","microbial_activity","amendments_applied",
        "years_cultivated","rainfall_mm_yr","irrigation_history"]
X7,y7=df7[feats7].fillna(0),df7["soil_quality_idx"]
X7tr,X7te,y7tr,y7te=train_test_split(X7,y7,test_size=0.2,random_state=42)
m7,m7n,m7cv,m7a=automl_reg(X7tr,y7tr,"Soil Quality"); y7p=m7.predict(X7te)
results["soil_quality"]={"type":"regression","task":"Desert Soil Quality Index","best_algo":m7n,
    "cv_r2":m7cv,"test_r2":round(float(r2_score(y7te,y7p)),4),"test_mae":round(float(mean_absolute_error(y7te,y7p)),4),
    "all_scores":m7a,"features":feats7,"feature_importance":feat_imp(m7,feats7),
    "gcc_note":"GCC soils high in gypsum & salinity — organic matter near zero without amendment"}
models["soil_quality"]=m7

# 8. Food Waste Prediction
print("\n[8/10] Food Waste Prediction")
waste_sectors=["Household","Restaurant","Hotel","Supermarket","Catering","School","Hospital"]
le8=LabelEncoder().fit(waste_sectors)
df8=pd.DataFrame({"sector":np.random.choice(waste_sectors,N,p=[0.35,0.20,0.15,0.12,0.08,0.05,0.05]),
    "month":np.random.randint(1,13,N),"is_ramadan":np.random.binomial(1,0.08,N),
    "is_eid":np.random.binomial(1,0.04,N),"household_size":np.random.randint(1,12,N),
    "income_tier":np.random.choice([1,2,3,4,5],N),"expat_pct":np.random.uniform(0.30,0.75,N),
    "buffet_style":np.random.binomial(1,0.35,N),"portion_control":np.random.binomial(1,0.30,N),
    "cold_chain_quality":np.random.choice([1,2,3,4,5],N),"food_literacy":np.random.choice([1,2,3,4,5],N),
    "temperature_c":np.random.choice([22,28,35,40,44,46],N),"storage_quality":np.random.choice([1,2,3,4,5],N),
    "purchase_planning":np.random.choice([1,2,3,4,5],N),"delivery_spoilage":np.random.beta(1,8,N),
    "menu_diversity":np.random.randint(5,50,N),"overbuying_idx":np.random.beta(3,4,N),
    "awareness_campaign":np.random.binomial(1,0.20,N),"penalty_regime":np.random.binomial(1,0.12,N),
    "composting_avail":np.random.binomial(1,0.15,N)})
df8["sector_enc"]=le8.transform(df8["sector"])
df8["waste_kg_person_day"]=(df8["income_tier"]*0.15+df8["is_ramadan"]*0.4+df8["is_eid"]*0.6
    +df8["buffet_style"]*0.3-df8["portion_control"]*0.15-df8["food_literacy"]*0.08
    -df8["purchase_planning"]*0.05+df8["overbuying_idx"]*0.5+df8["household_size"]*0.03
    +np.random.normal(0.5,0.15,N)).clip(0.1,3.5)
feats8=["sector_enc","month","is_ramadan","is_eid","household_size","income_tier","expat_pct",
        "buffet_style","portion_control","cold_chain_quality","food_literacy","temperature_c",
        "storage_quality","purchase_planning","delivery_spoilage","menu_diversity",
        "overbuying_idx","awareness_campaign","penalty_regime","composting_avail"]
X8,y8=df8[feats8].fillna(0),df8["waste_kg_person_day"]
X8tr,X8te,y8tr,y8te=train_test_split(X8,y8,test_size=0.2,random_state=42)
m8,m8n,m8cv,m8a=automl_reg(X8tr,y8tr,"Food Waste"); y8p=m8.predict(X8te)
results["food_waste"]={"type":"regression","task":"Food Waste Prediction","best_algo":m8n,
    "cv_r2":m8cv,"test_r2":round(float(r2_score(y8te,y8p)),4),"test_mae":round(float(mean_absolute_error(y8te,y8p)),4),
    "all_scores":m8a,"features":feats8,"feature_importance":feat_imp(m8,feats8),
    "gcc_note":"GCC wastes 33% of food — Ramadan/Eid buffets major driver; Kuwait 427kg/capita/yr"}
models["food_waste"]=m8

# 9. Aquaculture Output
print("\n[9/10] Aquaculture Output")
species=["Shrimp","Hamour","Seabream","Seabass","Tilapia","Oyster","Kingfish"]
le9=LabelEncoder().fit(species)
df9=pd.DataFrame({"species":np.random.choice(species,N,p=[0.20,0.20,0.15,0.15,0.12,0.08,0.10]),
    "farm_area_ha":np.random.lognormal(2,1.2,N).clip(0.1,500),"stocking_density":np.random.lognormal(2,0.8,N).clip(1,200),
    "water_temp_c":np.random.uniform(20,35,N),"salinity_ppt":np.random.normal(38,5,N).clip(25,45),
    "dissolved_oxygen":np.random.normal(7,1.5,N).clip(3,12),"ph":np.random.normal(7.8,0.5,N).clip(6.5,9),
    "feed_conversion_ratio":np.random.normal(1.8,0.4,N).clip(1.0,3.5),
    "disease_incidence":np.random.beta(1,8,N),"water_exchange_rate":np.random.beta(3,4,N),
    "aeration_quality":np.random.choice([1,2,3,4,5],N),"feed_quality":np.random.choice([1,2,3,4,5],N),
    "monitoring_freq":np.random.choice([1,2,3,4,5],N),"harvest_cycle_days":np.random.randint(60,365,N),
    "survival_rate_prev":np.random.beta(7,2,N),"summer_mortality_risk":np.random.beta(2,5,N),
    "desalination_proximity":np.random.uniform(1,100,N),"govt_support":np.random.binomial(1,0.40,N),
    "export_market":np.random.binomial(1,0.25,N),"technology_level":np.random.choice([1,2,3,4,5],N)})
df9["species_enc"]=le9.transform(df9["species"])
df9["output_tonnes_ha"]=(df9["survival_rate_prev"]*15+df9["feed_quality"]*0.8
    -df9["feed_conversion_ratio"]*2-df9["disease_incidence"]*10
    +df9["dissolved_oxygen"]*0.5-df9["summer_mortality_risk"]*5
    +df9["technology_level"]*0.5+np.random.normal(5,1,N)).clip(0.5,30)
feats9=["species_enc","farm_area_ha","stocking_density","water_temp_c","salinity_ppt",
        "dissolved_oxygen","ph","feed_conversion_ratio","disease_incidence","water_exchange_rate",
        "aeration_quality","feed_quality","monitoring_freq","harvest_cycle_days","survival_rate_prev",
        "summer_mortality_risk","desalination_proximity","govt_support","export_market","technology_level"]
X9,y9=df9[feats9].fillna(0),df9["output_tonnes_ha"]
X9tr,X9te,y9tr,y9te=train_test_split(X9,y9,test_size=0.2,random_state=42)
m9,m9n,m9cv,m9a=automl_reg(X9tr,y9tr,"Aquaculture Output"); y9p=m9.predict(X9te)
results["aquaculture"]={"type":"regression","task":"Aquaculture Output Prediction","best_algo":m9n,
    "cv_r2":m9cv,"test_r2":round(float(r2_score(y9te,y9p)),4),"test_mae":round(float(mean_absolute_error(y9te,y9p)),4),
    "all_scores":m9a,"features":feats9,"feature_importance":feat_imp(m9,feats9),
    "gcc_note":"Arabian Gulf Hamour & shrimp farming — summer heat mortality major constraint"}
models["aquaculture"]=m9

# 10. Vertical Farm ROI
print("\n[10/10] Vertical Farm ROI")
df10=pd.DataFrame({"farm_size_sqm":np.random.lognormal(5,1.2,N).clip(50,10000),
    "crop_enc":np.random.randint(0,8,N),"growing_layers":np.random.randint(2,20,N),
    "led_efficiency":np.random.beta(4,2,N),"automation_pct":np.random.beta(3,3,N),
    "yield_kg_sqm_yr":np.random.lognormal(3,0.6,N).clip(5,200),
    "electricity_cost_kwd":np.random.uniform(0.01,0.05,N),
    "water_cost_kwd":np.random.uniform(0.001,0.01,N),"labor_cost_kwd_mo":np.random.lognormal(7,0.8,N).clip(500,30000),
    "selling_price_kwd_kg":np.random.lognormal(1.5,0.6,N).clip(0.5,20),
    "local_market_share":np.random.beta(2,5,N),"supermarket_contract":np.random.binomial(1,0.35,N),
    "hotel_contract":np.random.binomial(1,0.25,N),"govt_subsidy":np.random.binomial(1,0.30,N),
    "capex_mkwd":np.random.lognormal(2,1,N).clip(0.05,10),"loan_rate":np.random.uniform(3,9,N),
    "tech_partner":np.random.binomial(1,0.40,N),"years_operation":np.random.randint(1,10,N),
    "halal_certified":np.random.binomial(1,0.85,N),"organic_certified":np.random.binomial(1,0.25,N)})
df10["annual_revenue_kwd"]=(df10["yield_kg_sqm_yr"]*df10["farm_size_sqm"]*df10["growing_layers"]
    *df10["selling_price_kwd_kg"]*0.5)
df10["annual_cost_kwd"]=(df10["electricity_cost_kwd"]*df10["farm_size_sqm"]*2000
    +df10["labor_cost_kwd_mo"]*12+df10["capex_mkwd"]*1000*0.12)
df10["roi_pct"]=((df10["annual_revenue_kwd"]-df10["annual_cost_kwd"])
    /df10["capex_mkwd"]/1000*100+df10["govt_subsidy"]*10
    +df10["supermarket_contract"]*8+df10["hotel_contract"]*5
    +np.random.normal(0,5,N)).clip(-50,150)
feats10=["farm_size_sqm","crop_enc","growing_layers","led_efficiency","automation_pct",
         "yield_kg_sqm_yr","electricity_cost_kwd","water_cost_kwd","labor_cost_kwd_mo",
         "selling_price_kwd_kg","local_market_share","supermarket_contract","hotel_contract",
         "govt_subsidy","capex_mkwd","loan_rate","tech_partner","years_operation",
         "halal_certified","organic_certified"]
X10,y10=df10[feats10].fillna(0),df10["roi_pct"]
X10tr,X10te,y10tr,y10te=train_test_split(X10,y10,test_size=0.2,random_state=42)
m10,m10n,m10cv,m10a=automl_reg(X10tr,y10tr,"Vertical Farm ROI"); y10p=m10.predict(X10te)
results["vertical_farm_roi"]={"type":"regression","task":"Vertical Farm ROI Prediction","best_algo":m10n,
    "cv_r2":m10cv,"test_r2":round(float(r2_score(y10te,y10p)),4),"test_mae":round(float(mean_absolute_error(y10te,y10p)),4),
    "all_scores":m10a,"features":feats10,"feature_importance":feat_imp(m10,feats10),
    "gcc_note":"Vertical farming ROI boosted by hotel contracts & govt food security subsidies"}
models["vertical_farm_roi"]=m10

# Dashboard
print("\nBuilding dashboard...")
plt.style.use("dark_background"); fig=plt.figure(figsize=(24,32),facecolor=DARK)
fig.suptitle("GCC Agriculture & Food Security AI — 10 Model Mega Batch\nAgenThink | Kuwait City",
             fontsize=22,fontweight="bold",color=GOLD,y=0.99)
gs=gridspec.GridSpec(5,4,figure=fig,hspace=0.58,wspace=0.38,top=0.96,bottom=0.03,left=0.06,right=0.97)
score_vals=[r.get("test_r2",r.get("test_acc",0)) for r in results.values()]
score_types=["R²" if r["type"]=="regression" else "Acc" for r in results.values()]
pal=[GREEN,RED,ORANGE,TEAL,GOLD,PURPLE,BLUE,CYAN,TEAL,GREEN]
short=["Crop\nYield","Food Import\nRisk","Greenhouse\nEnergy","Water\nEfficiency",
       "Food Price\nInflation","Livestock\nHealth","Soil\nQuality",
       "Food\nWaste","Aqua-\nculture","Vertical\nFarm ROI"]

ax0=fig.add_subplot(gs[0,:]); ax0.set_facecolor("#111827")
bars=ax0.bar(range(10),score_vals,color=pal,alpha=0.85,edgecolor=DARK,linewidth=1.5)
for bar,sv,st in zip(bars,score_vals,score_types):
    ax0.text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.01,f"{st}:{sv:.3f}",
             ha="center",va="bottom",fontsize=8.5,color=WHITE,fontweight="bold")
ax0.set_xticks(range(10)); ax0.set_xticklabels(short,fontsize=9,color=WHITE)
ax0.set_ylim(0,1.18); ax0.axhline(0.8,color=GREEN,linestyle="--",alpha=0.5)
ax0.set_title("AutoML Performance — All 10 GCC Agriculture & Food Security Models",color=GOLD,fontsize=13,pad=10)
ax0.tick_params(colors=WHITE); ax0.spines[["top","right"]].set_visible(False)

panels=[
    (gs[1,0],"Crop Yield by Type",df1.groupby("crop")["yield_kg_sqm"].mean().sort_values(),"barh",GREEN,"crop_yield"),
    (gs[1,1],"Food Import Risk Features",None,"fi",RED,"food_import_risk"),
    (gs[1,2],"Greenhouse Energy vs Temp",None,"scatter3",ORANGE,"greenhouse_energy"),
    (gs[1,3],"Water Efficiency by Irrigation",df4.groupby("irrigation_type")["water_use_efficiency"].mean(),"bar",TEAL,"water_efficiency"),
    (gs[2,0],"Food Inflation — Monthly",df5.groupby("month")["food_inflation_pct"].mean(),"bar_month",GOLD,"food_inflation"),
    (gs[2,1],"Livestock Risk Features",None,"fi",PURPLE,"livestock_health"),
    (gs[2,2],"Soil Quality Distribution",None,"hist",BLUE,"soil_quality"),
    (gs[2,3],"Food Waste — Ramadan vs Normal",None,"ramadan",CYAN,"food_waste"),
]
for spec,title,data,ptype,color,rkey in panels:
    ax=fig.add_subplot(spec); ax.set_facecolor("#111827")
    s=results[rkey].get("test_r2",results[rkey].get("test_acc",0))
    m="R²" if results[rkey]["type"]=="regression" else "Acc"
    if ptype=="barh" and data is not None:
        ax.barh(data.index,data.values,color=color,edgecolor=DARK,alpha=0.85)
    elif ptype=="fi":
        fi=dict(sorted(results[rkey]["feature_importance"].items(),key=lambda x:x[1])[-7:])
        ax.barh(list(fi.keys()),list(fi.values()),color=color,edgecolor=DARK)
    elif ptype=="scatter3":
        ax.scatter(df3["outside_temp_c"].values[:2000],df3["energy_kwh_sqm_mo"].values[:2000],alpha=0.3,s=8,color=color)
        ax.set_xlabel("Outside Temp (°C)",color=WHITE,fontsize=8); ax.set_ylabel("kWh/m²/mo",color=WHITE,fontsize=8)
    elif ptype=="bar" and data is not None:
        ax.bar(data.index,data.values,color=color,edgecolor=DARK,alpha=0.85)
    elif ptype=="bar_month":
        ml=["J","F","M","A","M","J","J","A","S","O","N","D"]
        ax.bar(ml,data.reindex(range(1,13)).fillna(0),color=color,edgecolor=DARK,alpha=0.85)
    elif ptype=="hist":
        ax.hist(df7["soil_quality_idx"],bins=35,color=color,alpha=0.75,edgecolor=DARK)
    elif ptype=="ramadan":
        cats=["Normal","Ramadan","Eid"]; vals=[df8[df8["is_ramadan"]==0]["waste_kg_person_day"].mean(),
            df8[df8["is_ramadan"]==1]["waste_kg_person_day"].mean(),df8[df8["is_eid"]==1]["waste_kg_person_day"].mean()]
        bc=[GREEN,GOLD,RED]; ax.bar(cats,vals,color=bc,edgecolor=DARK,alpha=0.85)
        ax.set_ylabel("kg/person/day",color=WHITE,fontsize=8)
    ax.set_title(f"{title}\n{m}={s:.3f}",color=GOLD,fontsize=10)
    ax.tick_params(colors=WHITE,labelsize=7); ax.spines[["top","right"]].set_visible(False)

ax9=fig.add_subplot(gs[3,:2]); ax9.set_facecolor("#111827")
aq_sp=df9.groupby("species")["output_tonnes_ha"].mean().sort_values(ascending=True)
ax9.barh(aq_sp.index,aq_sp.values,color=TEAL,edgecolor=DARK,alpha=0.85)
ax9.set_xlabel("Avg Tonnes/Ha",color=WHITE,fontsize=9)
ax9.set_title(f"Aquaculture Output by Species\nR²={results['aquaculture']['test_r2']:.3f}",color=GOLD,fontsize=11)
ax9.tick_params(colors=WHITE,labelsize=8); ax9.spines[["top","right"]].set_visible(False)

ax10=fig.add_subplot(gs[3,2:]); ax10.set_facecolor("#111827")
ax10.scatter(df10["selling_price_kwd_kg"].values[:2000],df10["roi_pct"].values[:2000],
             c=df10["govt_subsidy"].values[:2000],cmap="RdYlGn",s=10,alpha=0.5)
ax10.set_xlabel("Selling Price (KWD/kg)",color=WHITE,fontsize=9); ax10.set_ylabel("ROI (%)",color=WHITE,fontsize=9)
ax10.set_title(f"Vertical Farm ROI vs Price\nR²={results['vertical_farm_roi']['test_r2']:.3f}",color=GOLD,fontsize=11)
ax10.tick_params(colors=WHITE,labelsize=8); ax10.spines[["top","right"]].set_visible(False)

ax11=fig.add_subplot(gs[4,:3]); ax11.set_facecolor("#111827")
matrix=[]
for key in results:
    r=results[key]
    row=[r["all_scores"].get("RandomForest",0),r["all_scores"].get("GradientBoosting",0),
         r["all_scores"].get("ExtraTrees",0),r["all_scores"].get("LogisticRegression",r["all_scores"].get("Ridge",0)),
         r["all_scores"].get("DecisionTree",0)]
    matrix.append([max(0.0,float(v)) for v in row])
matrix=np.array(matrix)
im11=ax11.imshow(matrix,cmap="YlGn",aspect="auto",vmin=0.3,vmax=1.0)
for i in range(10):
    for j in range(5):
        ax11.text(j,i,f"{matrix[i,j]:.2f}",ha="center",va="center",fontsize=8,color="black" if matrix[i,j]>0.65 else WHITE)
ax11.set_xticks(range(5)); ax11.set_xticklabels(["RF","GB","ET","LR","DT"],color=WHITE,fontsize=9)
ax11.set_yticks(range(10)); ax11.set_yticklabels(short,color=WHITE,fontsize=8)
ax11.set_title("AutoML Algorithm Competition",color=GOLD,fontsize=12); plt.colorbar(im11,ax=ax11,fraction=0.03)

ax12=fig.add_subplot(gs[4,3]); ax12.set_facecolor("#111827"); ax12.axis("off")
lines=[("GCC AGRICULTURE AI",GOLD,12,True),("10 Models Trained",WHITE,10,True),("",WHITE,8,False),("Scores:",WHITE,9,True)]
for key,r in results.items():
    s=r.get("test_r2",r.get("test_acc",0)); m="R²" if r["type"]=="regression" else "Ac"
    c=GREEN if s>=0.8 else ORANGE if s>=0.5 else RED
    lines.append((f"{m}={s:.3f} {r['task'][:22]}",c,7.5,False))
y_pos=0.97
for txt,col,sz,bold in lines:
    ax12.text(0.03,y_pos,txt,transform=ax12.transAxes,fontsize=sz,color=col,fontweight="bold" if bold else "normal",va="top"); y_pos-=0.065

plt.savefig(f"{OUT}/gcc_agriculture_ai_dashboard.png",dpi=150,bbox_inches="tight",facecolor=DARK,edgecolor="none")
plt.close(); print("  ✓ Dashboard saved")

print("\nSaving models...")
for name,model in models.items(): joblib.dump(model,f"{OUT}/model_{name}.pkl")
with open(f"{OUT}/automl_results.json","w") as f: json.dump(results,f,indent=2)
readme="# GCC Agriculture & Food Security AI\n**AgenThink | Kuwait City**\n\n| # | Model | Type | Score |\n|---|-------|------|-------|\n"
for i,(key,r) in enumerate(results.items(),1):
    s=r.get("test_r2",r.get("test_acc",0)); m="R²" if r["type"]=="regression" else "Accuracy"
    readme+=f"| {i} | {r['task']} | {r['type'].title()} | {m}: {s:.3f} |\n"
readme+="\n## License\nMIT\n"
with open(f"{OUT}/README.md","w") as f: f.write(readme)

print("\n"+"="*65+"\n  AGRICULTURE AI — FINAL REPORT\n"+"="*65)
for key,r in results.items():
    s=r.get("test_r2",r.get("test_acc",0)); m="R²  " if r["type"]=="regression" else "Acc "
    flag="✅" if s>=0.75 else "⚠️ " if s>=0.50 else "📈"
    print(f"  {r['task']:<38} {r['best_algo']:<20} {m} {s:.4f}  {flag}")
total=sum(1 for r in results.values() if r.get("test_r2",r.get("test_acc",0))>=0.75)
print(f"\n  {total}/10 models ≥75%  |  ✅ Ready for GitHub\n"+"="*65)
