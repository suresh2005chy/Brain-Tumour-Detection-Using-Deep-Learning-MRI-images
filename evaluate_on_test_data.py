import os
from app import get_model_prediction, load_model
from collections import defaultdict

# Path to the testing data
test_dir = os.path.join(os.path.dirname(__file__), 'tumor data', 'Testing')
classes = ['glioma', 'meningioma', 'notumor', 'pituitary']

results = defaultdict(lambda: {'correct': 0, 'total': 0})

load_model()  # Ensure model is loaded

for class_name in classes:
    class_path = os.path.join(test_dir, class_name)
    if not os.path.isdir(class_path):
        continue
    for fname in os.listdir(class_path):
        if not (fname.lower().endswith('.jpg') or fname.lower().endswith('.jpeg') or fname.lower().endswith('.png')):
            continue
        img_path = os.path.join(class_path, fname)
        pred = get_model_prediction(img_path)
        results[class_name]['total'] += 1
        if pred == class_name or (pred == 'no tumor' and class_name == 'notumor'):
            results[class_name]['correct'] += 1

# Print results
print('Class-wise accuracy:')
total_correct = 0
total_images = 0
for class_name in classes:
    correct = results[class_name]['correct']
    total = results[class_name]['total']
    acc = (correct / total * 100) if total > 0 else 0
    print(f"{class_name}: {correct}/{total} correct ({acc:.2f}%)")
    total_correct += correct
    total_images += total

overall_acc = (total_correct / total_images * 100) if total_images > 0 else 0
print(f"\nOverall accuracy: {total_correct}/{total_images} correct ({overall_acc:.2f}%)")
