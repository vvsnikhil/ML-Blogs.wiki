**One of the major aspects of training your machine learning model is avoiding over fitting.**
The model will have a low accuracy if it is over fitting. This happens because your model is trying too hard to capture the noise in your training data set. By noise we mean the data points that don’t really represent the true properties of your data, but random chance. Learning such data points, makes your model more flexible, at the risk of overfitting.

_“Regularization is any modification we make to a learning algorithm that is intended to reduce its generalization error but not its training error.”_

**Let's take a look at the simple curve fitting problem to understand regularization and over-fitting**. Given a set of points (x1,y1),(x2,y2)...(xN,yN). Our goal is to find a model, which is a function y=f(x) that fits the given data. To do this, we can use the method least-square error.

For simplicity, suppose f(x) is just a first order linear function, f(x)=Wx+b. Our job is to figure out what W and b are. We set up an error function that looks like:

![](https://qph.fs.quoracdn.net/main-qimg-57b4dacf819bb21f9486400a770d86b7.webp)

To figure out what W and b are, we need to minimize the error function above. However, in minimizing the error function, we get into a problem called over-fitting, when the model we found fits very well with the training data but fails miserably if we apply new data (i.e, get another set of data points).

To do this, we introduce a new terms into the error function, which implies that the coefficient W are also derived from a random process. The error function now looks like:

![](https://qph.fs.quoracdn.net/main-qimg-4b3b20d5e998a28d12efc1e84fca74bf.webp)

**The added  term is call the regularized term that penalizes the large weights.**

To illustrate, suppose f(x) can be any order. To generate testing data, we first have a function y=g(x). Next, from points belonging to y=g(x), we added some noise and make those points our training data.  Our goal is to derive a function y=f(x) from those noisy points, that is as close to the original function y=g(x) as possible. The plot below shows over-fitting, where the derived function (the blue line) fits well with the training data but does not resemble the original function.

![](https://qph.fs.quoracdn.net/main-qimg-d04bddc44f10f9f6d094576a4ef7e719.webp)

After using regularization, the derived function looks much closer to the original function, as shown below:

![](https://qph.fs.quoracdn.net/main-qimg-7eafd07a9cdfe61925260f40c77cc1d1.webp)


Now Lets have a look at the impact of regularization in Machine learning and deep learning models one after the other:

