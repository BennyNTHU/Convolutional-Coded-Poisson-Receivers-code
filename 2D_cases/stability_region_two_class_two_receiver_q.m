clear all; close all;

global deg_dist exc_deg_dist

% num_of_class: decide the number of different class of traffic
num_of_class = 2;
% num_of_receiver: decide the number of different class of receiver
num_of_receiver = 2;
% numer of iteration
itetime=500; 

% class 1 user degree distribution x^5 
% class 2 user degree distribution 0.5102x^2+0.4898x^4 
deg_dist = [0 0 0 0 0 1 0; 0 0 0.5102 0 0.4898 0 0];
% Compute the excess degree distributions of these two classes
% normalization to 1
deg_dist = deg_dist./sum(deg_dist,2); 
% differentiation
exc_deg_dist = ((0:length(deg_dist)-1).*deg_dist);
mean_degree = sum(exc_deg_dist,2);
exc_deg_dist = exc_deg_dist(:,2:end);
exc_deg_dist = exc_deg_dist./sum(exc_deg_dist,2);



delta = 0.001;
% the range of G1 and G2
%the array of normalized poisson offered load
G_array = 0:delta:0.9;
%the four routing policy: nonuniform sharing, complete sharing,
%receiver reservation, and nearly complete partitioning
r11(1,1,:) = [0.3 0.5 0.5 0.9];
r21(1,1,:) = [0.7 0.5 0 0];
F1(1,1,:) = [0.5 0.5 0.5 0.5];
%q: the user end of a randomly selected edge has not been successfully received
% q1^{(0)=q2^{(0)=1       
q1 = ones(length(G_array),length(G_array),length(r11));
q2 = ones(length(G_array),length(G_array),length(r11));
%the array of the combination of G1 and G2
[G_1, G_2]=meshgrid(G_array,G_array);

% choose G1 and G2 to record the phase
G1 = 0.705; %0.42
G2 = 0;%0.355
%record the phase of q1 and q2
q1_phase = zeros(length(r11),itetime);
q2_phase = zeros(length(r11),itetime);
% carry out itetime number of iterations
for i_7 = 1 : itetime
    %1-p1: the success prob of receiver end of a randomly selected class 1 edge can be successfully
    %received
    P_suc1 = P_suc(r11,r21,F1,G_1,G_2,q1,q2,mean_degree,1);
    %1-p2: the success prob of receiver end of a randomly selected class 2 edge can be successfully
    %received
    P_suc2 = P_suc(r11,r21,F1,G_1,G_2,q1,q2,mean_degree,2);
    q1 = lambda(1-P_suc1,1);   %q1 is the excess degree of p1
    q2 = lambda(1-P_suc2,2);   %q2 is the excess degree of p2
    %record each iteration of q1
    q1_phase(:,i_7) = q1(round(G2/delta+1),round(G1/delta+1),:);
    %record each iteration of q2
    q2_phase(:,i_7) = q2(round(G2/delta+1),round(G1/delta+1),:);
end
%the complement success prob of class 1 user
%P_err1 = Lambda(1-P_suc(r11,r21,F1,G_1,G_2,q1,q2,mean_degree,1),1);
%the complement success prob of class 2 user
%P_err2 = Lambda(1-P_suc(r11,r21,F1,G_1,G_2,q1,q2,mean_degree,2),2);
%save data
% save('stability_multi_receiver_delta3_i500_q.mat')


%load data
load('stability_multi_receiver_delta3_i500_q.mat')
threshold = 1e-5; %if p is smaller than threshold then we view p as 0
                  %then the threshold of q is lambda(threshold)
                  %if q is smaller than lambda(threshold) then we view q as 0
%plot the stability regions of class 1 users if q is 0 then the G=(G1,G2)
%is stable
figure(1)
hold on
contour(G_array,G_array,q1(:,:,1),[0 lambda(threshold,1)],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
h1 = plot(NaN, ':','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
contour(G_array,G_array,q1(:,:,2),[0 lambda(threshold,1)],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h2 = plot(NaN, '--','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,q1(:,:,3),[0 lambda(threshold,1)],'Color',[0.6350 0.0780 0.1840],'linestyle','-','LineWidth',2)
h3 = plot(NaN, '-','Color',[0.6350 0.0780 0.1840],'LineWidth',2);
contour(G_array,G_array,q1(:,:,4),[0 lambda(threshold,1)],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2 h3 h4],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))],['r_{11} = ' sprintf('%4.1f', r11(3))  ', r_{21} = ' sprintf('%4.1f', r21(3))],['r_{11} = ' sprintf('%4.1f', r11(4))  ', r_{21} = ' sprintf('%4.1f', r21(4))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 0.75 0 0.9])
grid on
% saveas(gcf,'capacity_q1_degree1_5_degree2_0505_v1','png')
% saveas(gcf,'capacity_q1_degree1_5_degree2_0505_v1','fig')
% saveas(gcf,'capacity_q1_degree1_5_degree2_0505_v1','eps')

%plot the stability regions of class 2 users if q is 0 then the G=(G1,G2)
%is stable
figure(2)
hold on
contour(G_array,G_array,q2(:,:,1),[0 lambda(threshold,2)],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
h1 = plot(NaN, ':','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
contour(G_array,G_array,q2(:,:,2),[0 lambda(threshold,2)],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h2 = plot(NaN, '--','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,q2(:,:,3),[0 lambda(threshold,2)],'Color',[0.6350 0.0780 0.1840],'linestyle','-','LineWidth',2)
h3 = plot(NaN, '-','Color',[0.6350 0.0780 0.1840],'LineWidth',2);
contour(G_array,G_array,q2(:,:,4),[0 lambda(threshold,2)],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2 h3 h4],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))],['r_{11} = ' sprintf('%4.1f', r11(3))  ', r_{21} = ' sprintf('%4.1f', r21(3))],['r_{11} = ' sprintf('%4.1f', r11(4))  ', r_{21} = ' sprintf('%4.1f', r21(4))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 0.75 0 0.9])
grid on

%plot the phase of q1 at G = (G1,G2)
% q1_phase_x = [q1_phase(:,end-1:-1:1) ones(length(r11),1)];
% q1_phase = q1_phase(:,end:-1:1);
% figure(3)
% hold on
% h1 = plot(q1_phase_x(1,:),q1_phase(1,:),'x-','Color',[0.9290, 0.6940, 0.1250]);
% h2 = plot(q1_phase_x(2,:),q1_phase(2,:),'x-','Color',[0, 0.4470, 0.7410]);
% h3 = plot(q1_phase_x(3,:),q1_phase(3,:),'x-','Color',[0.6350 0.0780 0.1840]);
% h4 = plot(q1_phase_x(4,:),q1_phase(4,:),'x-','Color',[0.4660, 0.6740, 0.1880]);
% legend([h1 h2 h3 h4],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))],['r_{11} = ' sprintf('%4.1f', r11(3))  ', r_{21} = ' sprintf('%4.1f', r21(3))],['r_{11} = ' sprintf('%4.1f', r11(4))  ', r_{21} = ' sprintf('%4.1f', r21(4))],'Location', 'northwest', 'AutoUpdate','off')
% plot(0:0.001:1,0:0.001:1,'k')
% title(['G_1 = ', num2str(G1), ', G_2 = ', num2str(G2)])
% grid on
% saveas(gcf,'q1_phase_nonconcave','jpg')
% saveas(gcf,'q1_phase_nonconcave','fig')
% saveas(gcf,'q1_phase_nonconcave','eps')


function Lam = Lambda(x,class)
    global deg_dist
    Lam = 0;
    for i = 1 : length(deg_dist)
        % Lambda(x) = p_0*x^0+p_1*x^1+......
        Lam = Lam + deg_dist(class,i)*x.^(i-1);
    end
end

function lam = lambda(x,class)
    global exc_deg_dist
    lam = 0;
    for i = 1 : length(exc_deg_dist)
        % lambda(x) = exc_p_0*x^0+exc_p_1*x^1+......
        lam = lam + exc_deg_dist(class,i)*x.^(i-1);
    end
end

function p_suc = P_suc(r11,r21,F1,G_1,G_2,q1,q2,mean_degree,class)
    %the reduced rho of receiver 1
    temprhomatrix1 = r11.*repmat(G_1,size(r11)).*q1*mean_degree(1)./F1+r21.*repmat(G_2,size(r11)).*q2*mean_degree(2)./F1;
    %the reduced rho of receiver 2                             
    temprhomatrix2 = (1-r11).*repmat(G_1,size(r11)).*q1*mean_degree(1)./(1-F1)+(1-r21).*repmat(G_2,size(r11)).*q2*mean_degree(2)./(1-F1);
    
    if class==1
        p_suc = r11.*exp(-temprhomatrix1)+(1-r11).*exp(-temprhomatrix2); % compute the sucess probabilties for class 1 users
    elseif class==2
        p_suc = r21.*exp(-temprhomatrix1)+(1-r21).*exp(-temprhomatrix2); % compute the sucess probabilties for class 2 users
    end
end