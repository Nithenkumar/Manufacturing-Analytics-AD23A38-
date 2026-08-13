import os; os.environ['LOKY_MAX_CPU_COUNT']='1'; os.environ['OMP_NUM_THREADS']='1'
import sys; sys.path.insert(0, r'd:\manufact')

# Clear module cache between tests
import importlib
import src.predict as pm
pm._cache.clear()

from src.predict import predict_single

def show(label, r):
    anom = "ANOMALY" if r['is_anomaly'] else "normal"
    ci   = "C" if r['is_anomaly_centroid'] else " "
    ii   = "I" if r['is_anomaly_iforest'] else " "
    print(f"  {label:30s}  {r['predicted_kwh']:6.2f} kWh  Cluster {r['cluster_id']} ({r['cluster_label']:12s})  [{anom}] centroid={ci} iforest={ii}  score={r['anomaly_score']:.4f}  warnings={r['warnings']}")

print("=== Normal operating conditions ===")
show("Max Load, 2pm weekday",   predict_single({'hour':14,'minute':0,'month':6,'day':15,'day_of_week':'Monday','week_status':'Weekday','load_type':'Maximum_Load','lagging_reactive':50.0,'leading_reactive':8.0,'lagging_pf':75.0,'leading_pf':80.0,'co2':0.050}))
show("Medium Load, 10am weekday",predict_single({'hour':10,'minute':30,'month':3,'day':20,'day_of_week':'Wednesday','week_status':'Weekday','load_type':'Medium_Load','lagging_reactive':25.0,'leading_reactive':5.0,'lagging_pf':80.0,'leading_pf':85.0,'co2':0.025}))
show("Light Load, 2am weekend", predict_single({'hour':2,'minute':0,'month':6,'day':15,'day_of_week':'Sunday','week_status':'Weekend','load_type':'Light_Load','lagging_reactive':2.0,'leading_reactive':0.5,'lagging_pf':90.0,'leading_pf':92.0,'co2':0.002}))
show("Avg inputs (means)",       predict_single({'hour':12,'minute':0,'month':6,'day':15,'day_of_week':'Tuesday','week_status':'Weekday','load_type':'Medium_Load','lagging_reactive':13.0,'leading_reactive':3.9,'lagging_pf':80.6,'leading_pf':84.4,'co2':0.012}))

print()
print("=== Anomalous inputs (extreme values) ===")
show("Extreme reactive power",   predict_single({'hour':3,'minute':0,'month':1,'day':1,'day_of_week':'Monday','week_status':'Weekday','load_type':'Maximum_Load','lagging_reactive':96.9,'leading_reactive':27.0,'lagging_pf':10.0,'leading_pf':5.0,'co2':0.070}))
show("Near-zero power, max load",predict_single({'hour':14,'minute':0,'month':6,'day':15,'day_of_week':'Monday','week_status':'Weekday','load_type':'Maximum_Load','lagging_reactive':0.1,'leading_reactive':0.1,'lagging_pf':0.0,'leading_pf':0.0,'co2':0.0}))

print()
print("=== Validation (bad inputs) ===")
show("PF > 100 clamped",         predict_single({'hour':8,'minute':0,'month':1,'day':5,'day_of_week':'Tuesday','week_status':'Weekday','load_type':'Medium_Load','lagging_reactive':10.0,'leading_reactive':2.0,'lagging_pf':150.0,'leading_pf':-5.0,'co2':0.010}))

print()
print("=== Load type sensitivity ===")
for lt in ['Light_Load', 'Medium_Load', 'Maximum_Load']:
    r = predict_single({'hour':14,'minute':0,'month':6,'day':15,'day_of_week':'Monday','week_status':'Weekday','load_type':lt,'lagging_reactive':13.0,'leading_reactive':3.9,'lagging_pf':80.6,'leading_pf':84.4,'co2':0.012})
    print(f"  {lt:15s}: {r['predicted_kwh']:.2f} kWh | Cluster {r['cluster_id']}")
