import numpy as np

class Network:

    
    def __init__(self):
        self.w1 = np.random.normal()
        self.w2 = np.random.normal()
        self.w3 = np.random.normal()
        self.w4 = np.random.normal()
        self.w5 = np.random.normal()
        self.w6 = np.random.normal()
        
        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()
    

    
    def sigmoid(self, x):

        return 1/(1 + np.exp(-x))


    def sigmoid_turev(self, x):

        sig = self.sigmoid(x)
        result = sig*(1-sig)

        return result
    

    def mse_loss(self, real, prediction):

        return ((real-prediction)**2).mean()

    
    def feedforward(self, row):
        
        # h1 noronu
        h1 = self.sigmoid((self.w1 * row[0]) + (self.w2*row[1]) + self.b1)

        # h2 noronu
        h2 = self.sigmoid((self.w3 * row[0]) + (self.w4 * row[1]) + self.b2)

        # O1 noronu (tahmin noronu)
        o1 = self.sigmoid((self.w5 * h1) + (self.w6 * h2) + self.b3) 

        return o1
    


    def train(self, data, labels):

        learning_rate = 0.001
        epochs = 100000

        for epoch in range(epochs):
            for x, y in zip(data, labels):

                sumH1 = (self.w1 * x[0]) + (self.w2 * x[1]) + self.b1
                H1 = self.sigmoid(sumH1)

                sumH2 = (self.w3 * x[0]) + (self.w4 * x[1]) + self.b2
                H2 = self.sigmoid(sumH2)

                sumO1 = (self.w5 * sumH1) + (self.w6 * sumH2) + self.b3
                O1 = self.sigmoid(sumO1)

                prediction = O1

                dLoss_dPrediction = -2*(y- prediction)

                dH1_dW1 = x[0] * self.sigmoid_turev(sumH1)
                dH1_dW2 = x[1] * self.sigmoid_turev(sumH1)
                dH1_dB1 = self.sigmoid_turev(sumH1)


                dH2_dW3 = x[0] * self.sigmoid_turev(sumH2)
                dH2_dW4 = x[1] * self.sigmoid_turev(sumH2)
                dH2_dB2 = self.sigmoid_turev(sumH2)

                dPrediction_dW5 = sumH1 * self.sigmoid_turev(sumO1)
                dPrediction_dW6 = sumH2 * self.sigmoid_turev(sumO1)
                dPrediction_dB3 = self.sigmoid_turev(sumO1)

                dPrediction_dH1 = self.w5 * self.sigmoid_turev(sumO1)
                dPrediction_dH2 = self.w6 * self.sigmoid_turev(sumO1)

                #h1 icin guncelleme
                self.w1 = self.w1 - (learning_rate*dLoss_dPrediction*dPrediction_dH1*dH1_dW1)
                self.w2 = self.w2 - (learning_rate*dLoss_dPrediction*dPrediction_dH1*dH1_dW2)
                self.b1 = self.b2 - (learning_rate*dLoss_dPrediction*dPrediction_dH1*dH1_dB1)

                #h2 ıcın guncelleme
                self.w3 = self.w3 - (learning_rate*dLoss_dPrediction*dPrediction_dH2*dH2_dW3)
                self.w4 = self.w4 - (learning_rate*dLoss_dPrediction*dPrediction_dH2*dH2_dW4)
                self.b2 = self.b2 - (learning_rate*dLoss_dPrediction*dPrediction_dH2*dH2_dB2)

                #O1 icin guncelleme
                self.w5 = self.w5 - (learning_rate*dLoss_dPrediction*dPrediction_dW5)
                self.w6 = self.w6 - (learning_rate*dLoss_dPrediction*dPrediction_dW6)
                self.b3 = self.b3 - (learning_rate*dLoss_dPrediction*dPrediction_dB3)

            predictions = np.apply_along_axis(self.feedforward,1,data)
            loss = self.mse_loss(labels,predictions)
            print("Devir: %d Loss: %.5f" % (epoch,loss))



data = np.array([ #Boy #Kilo
                  [5,    4 ],
                  [15,   5 ], 
                  [-6,  -26],  
                  [-24, -15],  
                  [-15, -6 ],  
                  [7,  -15]    
])

labels = np.array([
                0, 
                0,
                1, 
                1,
                0, 
                1, 
          ])

network = Network()

network.train(data, labels)


X = [20, 9]
prediction = network.feedforward(X)

if(prediction > 0.5): 
    print('X Cinsiyeti : Kadın  |' , 'Value : ' , prediction)
else: 
    print('X Cinsiyeti : Erkek  |' , 'Value : ' , prediction)



    
        