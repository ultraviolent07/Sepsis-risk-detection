import pickle 
with open('models/xgb_artifacts.pkl', 'rb') as f: 
    a = pickle.load(f) 
a['top_features'] = [(f, v) for f, v in a['top_features'] if f != 'LOS'] 
with open('models/xgb_artifacts.pkl', 'wb') as f: 
    pickle.dump(a, f) 
print('Done', a['top_features']) 
