import pickle
import pandas as pd

# import the ml model
with open('model/model.pkl', 'rb') as f:
    model = pickle.load(f)

#Getting classes labels
class_labels=model.classes_.tolist()

def predict_output(user_input:dict):
    input_df=pd.DataFrame([user_input])
    
    predicted_class=model.predict(input_df)[0]

    probabilities=model.predict_proba(input_df)[0]
    confidence=max(probabilities)

    #create Map {class Name:probability}
    class_prob=dict(zip(class_labels,map(lambda p:round(p,4),probabilities)))

    return {
        'Predicted Category':predicted_class,
        'Confidence':round(confidence,4),
        'class probabilities':class_prob
    }