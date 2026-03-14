import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
import joblib

class AISmartExpenseCategory:
    def __init__(self):
        self.model = None
        self.categories = {
            'Groceries': ['walmart', 'kroger', 'whole foods', 'grocery', 'supermarket'],
            'Dining': ['restaurant', 'cafe', 'mcdonalds', 'burger', 'pizza', 'lunch', 'dinner'],
            'Transportation': ['gas', 'fuel', 'uber', 'lyft', 'taxi', 'bus', 'train'],
            'Entertainment': ['netflix', 'spotify', 'movie', 'cinema', 'concert', 'game'],
            'Shopping': ['amazon', 'target', 'mall', 'clothing', 'electronics'],
            'Utilities': ['electric', 'water', 'internet', 'phone', 'bill'],
            'Healthcare': ['pharmacy', 'hospital', 'doctor', 'medical', 'drugstore'],
            'Housing': ['rent', 'mortgage', 'home depot', 'furniture']
        }
        
    def create_training_data(self, num_samples=1000):
        """Generate synthetic training data"""
        descriptions = []
        labels = []
        
        for category, keywords in self.categories.items():
            for _ in range(num_samples // len(self.categories)):
                # Create synthetic descriptions
                desc = f"{keywords[_ % len(keywords)]} purchase {_}"
                descriptions.append(desc)
                labels.append(category)
        
        return descriptions, labels
    
    def train_model(self):
        """Train the AI model"""
        descriptions, labels = self.create_training_data()
        
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=1000, stop_words='english')),
            ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
        ])
        
        self.model.fit(descriptions, labels)
        print("Model trained successfully!")
    
    def predict(self, expense_description):
        """Predict category for expense description"""
        if self.model is None:
            self.train_model()
        
        prediction = self.model.predict([expense_description])[0]
        probability = self.model.predict_proba([expense_description]).max()
        
        return {
            'description': expense_description,
            'predicted_category': prediction,
            'confidence': round(probability, 4),
            'all_probabilities': dict(zip(
                self.model.classes_, 
                self.model.predict_proba([expense_description])[0]
            ))
        }
    
    def save_model(self, filename='expense_model.pkl'):
        """Save trained model"""
        joblib.dump(self.model, filename)
        print(f"Model saved as {expense_model}")
    
    def load_model(self, filename='expense_model.pkl'):
        """Load trained model"""
        self.model = joblib.load(filename)
        print(f"Model loaded from {expense_model}")

# Usage Example
def main():
    # Initialize the smart categorizer
    expense_ai = AISmartExpenseCategory()
    
    # Sample expenses to categorize
    expenses = [
        "weekly groceries at walmart",
        "lunch at mcdonalds with friends",
        "netflix subscription renewal",
        "gas fillup at shell station",
        "amazon prime shopping",
        "electricity bill payment",
        "starbucks coffee morning",
        "uber ride to airport"
    ]
    
    print("AI-Powered Smart Expense Categorization")
    print("=" * 50)
    
    for expense in expenses:
        result = expense_ai.predict(expense)
        print(f"\nExpense: {result['description']}")
        print(f"Category: {result['predicted_category']}")
        print(f"Confidence: {result['confidence']:.2%}")
        
        # Show top 3 probable categories
        top_categories = sorted(
            result['all_probabilities'].items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:3]
        
        print("Top categories:")
        for cat, prob in top_categories:
            print(f"  - {cat}: {prob:.2%}")

if __name__ == "__main__":
    main()