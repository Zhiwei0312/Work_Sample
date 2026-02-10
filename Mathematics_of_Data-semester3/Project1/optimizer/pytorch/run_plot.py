import matplotlib.pyplot as plt
import pickle
import os

outdir='output'
if not os.path.exists(outdir):
    os.makedirs(outdir)

os.system('python main.py --optimizer sgd --learning_rate 1e-2 --output='+outdir+'/sgd.pkl')
os.system('python main.py --optimizer momentumsgd --learning_rate 1e-2 --output='+outdir+'/momentumsgd.pkl')
os.system('python main.py --optimizer rmsprop --learning_rate 1e-2 --output='+outdir+'/rmsprop.pkl')
os.system('python main.py --optimizer adam --learning_rate 1e-2 --output='+outdir+'/adam.pkl')
os.system('python main.py --optimizer adagrad --learning_rate 1e-2 --output='+outdir+'/adagrad.pkl')
optimizers = [u'sgd', u'momentumsgd', u'rmsprop', u'adam', u'adagrad']
#optimizers = [u'adagrad']

# Plots the training losses.
for optimizer in optimizers:
   # de = os.path.join(outdir, optimizer+u".pkl")
   # data = pickle.load(open(de, "rb"), encoding = 'iso-8859-1')
   data = pickle.load(open(outdir+'/'+optimizer+".pkl", "rb"), encoding = 'iso-8859-1')
   plt.plot(data['train_loss'], label=optimizer)


plt.ylabel('Trainig loss')
plt.xlabel('Epochs')
plt.legend()
plt.savefig('loss.pdf')
plt.title('learning rate = 1e-2')
plt.show()


# Plots the training accuracies.
for optimizer in optimizers:
    data = pickle.load(open(outdir+'/'+optimizer+".pkl", "rb"), encoding = 'iso-8859-1')
    plt.plot(data['train_accuracy'], label=optimizer)
plt.ylabel('Trainig accuracy')
plt.xlabel('Epochs')
plt.legend()
plt.savefig('accuracy.pdf')
plt.title('learning rate = 1e-2')
plt.show()

