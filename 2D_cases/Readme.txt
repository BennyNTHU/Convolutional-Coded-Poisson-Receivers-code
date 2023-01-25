環境: IRSA with two classes of users and two classes of receivers
可調整參數: routing policy, degree distribution
畫圖: draw the stability region according to routing policy and degree distribution

code:
1. stability_region_two_class_two_receiver_p.m
說明: stability regions is obtained from the iteration of p(the receiver end of a randomly selected edge has not been successfully received)
if p=0: the G=(G1,G2) is stable
else: unstable
2. stability_region_two_class_two_receiver_q.m
說明: stability regions is obtained from the iteration of q(the user end of a randomly selected edge has not been successfully received)
if q=0: the G=(G1,G2) is stable
else: unstable


命名規則:
delta3: the grid search with the step size of 0.001 for both G1 and G2.
i500: the iteration number is 500