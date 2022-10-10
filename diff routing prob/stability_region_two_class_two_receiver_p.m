clear all; close all;

% Parameters setting
global deg_dist exc_deg_dist

% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;
% number of iteration
itetime=500; 
% number of stages
L=40;
%smooth window size
w=2;

%class 1 degree distribution x^5 
%class 2 degree distribution 0.5102x^2+0.4898x^4 
deg_dist = [0 0 0 0 0 1 0; 0 0 0.5102 0 0.4898 0 0];

% Compute the excess degree distributions of these two classes
% normalization to 1
deg_dist = deg_dist./sum(deg_dist,2); 
% differentiation
exc_deg_dist = ((0:length(deg_dist)-1).*deg_dist);
mean_degree = sum(exc_deg_dist,2);
exc_deg_dist = exc_deg_dist(:,2:end);
exc_deg_dist = exc_deg_dist./sum(exc_deg_dist,2);

delta = 0.1; % step size of G
% the rangoe of G1 and G2
%the array of normalized poisson offered load
G_array = 0:delta:0.9;
%the four routing policy: nonuniform sharing, complete sharing,
%receiver reservation, and nearly complete partitioning. Note that
%r11+r12=1 and r21+r22=1.
r11(1,1,:,:) = reshape(repmat([0.3 0.5 0.5 0.9],1,L), 1,1,4,L); % dimension: 1*1*40*4
r21(1,1,:,:) = reshape(repmat([0.3 0.5 0.5 0.9],1,L), 1,1,4,L); % dimension: 1*1*40*4
F1(1,1,:,:) = reshape(repmat([0.5 0.5 0.5 0.5],1,L), 1,1,4,L); % dimension: 1*1*40*4
%p: the receiver end of a randomly selected edge has not been successfully received
% p1^{(0)}=p2^{(0)}=1. The first two dimensions represents for (G1, G2),
% the third dimension is 4 edge types. The fourth is the dimension for
% stage.
size_r11 = size(r11);
p1 = ones(length(G_array),length(G_array),size_r11(3),L);
p2 = ones(length(G_array),length(G_array),size_r11(3),L);
p1(:,:,:,L-w+2:L)=0; % The last w-1 copies are punctured
p2(:,:,:,L-w+2:L)=0;
%the array of the combination of G1 and G2
[G_1, G_2]=meshgrid(G_array,G_array);

% Iterations
% carry out itetime number of iterations. Note that there are L stages here
% The class, stages and G are all independent. Hence we only need one loop
for i_7 = 1 : 2%itetime
    %the reduced rho
    temprhomatrix1 = zeros(size(p1));
    temprhomatrix2 = zeros(size(p2));
    for l=1:L
        for s=max(1,l-w+1):l % Luckily it's punctured! Otherwise how hard would it be...
            %the reduced rho of receiver 1
            rho_11_temp = r11.*repmat(G_1,size(r11)).*lambda(p1,1)*mean_degree(1)./F1;
            rho_21_temp = r21.*repmat(G_2,size(r11)).*lambda(p2,2)*mean_degree(2)./F1;
            temprhomatrix1(:,:,:,l) = temprhomatrix1(:,:,:,l) + rho_11_temp(:,:,:,s) + rho_21_temp(:,:,:,s);
            %the reduced rho of receiver 2
            rho_12_temp = (1-r11).*repmat(G_1,size(r11)).*lambda(p1,1)*mean_degree(1)./(1-F1);
            rho_22_temp = (1-r21).*repmat(G_2,size(r11)).*lambda(p2,2)*mean_degree(2)./(1-F1);
            temprhomatrix2(:,:,:,l) = temprhomatrix2(:,:,:,l) + rho_12_temp(:,:,:,s) + rho_22_temp(:,:,:,s);
        end
    end
    
    %the success prob of receiver end of a randomly selected edge
    P_suc1 = zeros(size(p1));
    P_suc2 = zeros(size(p2));
    for l=1:L
        for s=l:min(l+w-1,L)
            %the success prob of receiver end of a randomly selected class 1 edge can be successfully received
            P_suc1_temp = r11.*exp(-temprhomatrix1)+(1-r11).*exp(-temprhomatrix2);
            P_suc1(:,:,:,l) = P_suc1(:,:,:,l) + P_suc1_temp(:,:,:,s);
            %the success prob of receiver end of a randomly selected class
            %2 edge can be successfully received
            P_suc2_temp = r21.*exp(-temprhomatrix1)+(1-r21).*exp(-temprhomatrix2);
            P_suc2(:,:,:,l) = P_suc2(:,:,:,l) + P_suc2_temp(:,:,:,s);
        end
    end
    P_suc1 = (1/w).*P_suc1;
    P_suc2 = (1/w).*P_suc2;
    
    %Update p1 and p2
    p1 =  1-P_suc1;   
    p2 =  1-P_suc2;   
end

%save data
save('stability_multi_receiver_delta3_i500_p.mat')
%load data
load('stability_multi_receiver_delta3_i500_p.mat')
threshold = 10^-5; % if p<=threshold then we consider p=0

%plot the stability regions of class 1 users if p is 0 then the G=(G1,G2)
%is stable
figure(1)
hold on
% If converges finely, all the copies should have same percolation
% boundary. Hence we may just see the middle.
contour(G_array,G_array,p1(:,:,2,L/2),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, '--','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,3,L/2),[0 threshold],'Color',[0.6350 0.0780 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '-','Color',[0.6350 0.0780 0.1840],'LineWidth',2);
contour(G_array,G_array,p1(:,:,4,L/2),[0 threshold],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
h3 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
contour(G_array,G_array,p1(:,:,1,L/2),[0 threshold],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
h4 = plot(NaN, ':','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
legend([h1 h2 h3 h4],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1','r_{11} = 0.9, r_{12} = 0.1, r_{21} = 0, r_{22} = 1','r_{11} = 0.3, r_{12} = 0.7, r_{21} = 0.7, r_{22} = 0.3')
xlabel('G_1')
ylabel('G_2')
axis([0 0.75 0 0.9])
grid on

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2)
%is stable
figure(2)
hold on
contour(G_array,G_array,p2(:,:,1),[0 threshold],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
h1 = plot(NaN, ':','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
contour(G_array,G_array,p2(:,:,2),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h2 = plot(NaN, '--','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p2(:,:,3),[0 threshold],'Color',[0.6350 0.0780 0.1840],'linestyle','-','LineWidth',2)
h3 = plot(NaN, '-','Color',[0.6350 0.0780 0.1840],'LineWidth',2);
contour(G_array,G_array,p2(:,:,4),[0 threshold],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2 h3 h4],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))],['r_{11} = ' sprintf('%4.1f', r11(3))  ', r_{21} = ' sprintf('%4.1f', r21(3))],['r_{11} = ' sprintf('%4.1f', r11(4))  ', r_{21} = ' sprintf('%4.1f', r21(4))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 0.75 0 0.9])
grid on

%plot 3D surface of p1 of policy 1
figure(3)
h = surf(G_array,G_array,p1(:,:,1));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('q_1')
grid on
%plot 3D surface of p2 of policy 1
figure(4)
h = surf(G_array,G_array,p2(:,:,1));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('q_2')
grid on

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

function sub = sub(a,b,L) % subtraction module L
    if a-b>0
        sub = a-b;
    else
        sub = a+L-b;
    end
end