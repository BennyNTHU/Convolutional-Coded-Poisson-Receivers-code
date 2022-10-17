close all;


% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;
% number of stages
L=40;
%smooth window size
w=3;
% number of iteration
itetime=2500;

%class 1 degree distribution x^5 
%class 2 degree distribution 0.5102x^2+0.4898x^4 
deg_dist = gpuArray([0 0 0 0 0 1 0; 0 0 0.5102 0 0.4898 0 0]);

% Compute the excess degree distributions of these two classes
% normalization to 1
deg_dist = gpuArray(deg_dist./sum(deg_dist,2)); 
% differentiation
exc_deg_dist = ((0:length(deg_dist)-1).*deg_dist);
mean_degree = gpuArray(sum(exc_deg_dist,2));
exc_deg_dist = exc_deg_dist(:,2:end);
exc_deg_dist = exc_deg_dist./sum(exc_deg_dist,2);
md1 = mean_degree(1);
md2 = mean_degree(2);

delta = 0.001; % step size of G
% the rangoe of G1 and G2
%the array of normalized poisson offered load
G_array = gpuArray(0:delta:1);
%the four routing policy: nonuniform sharing, complete sharing,
%receiver reservation, and nearly complete partitioning. Note that
%r11+r12=1 and r21+r22=1.
r11 = gpuArray([0.5 0.5].'); 
r21 = gpuArray([0.5 0].'); 
F1 = gpuArray([0.5 0.5].');

%load data
p1, p2=load('stability_multi_receiver_w=3_L=40.mat');
threshold = 10^-5; % if p<=threshold then we consider p=0

%plot the stability regions of class 1 users if p is 0 then the G=(G1,G2)
%is stable
figure(1)
hold on
% If converges finely, all the copies should have same percolation
% boundary. Hence we may just see the middle. Don't be frightened by the
% numbers, they're just color codes
contour(G_array,G_array,p1(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p1(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
%contour(G_array,G_array,p1(:,:,3,3),[0 threshold],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
%h3 = plot(NaN, '-','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
%contour(G_array,G_array,p1(:,:,4,3),[0 threshold],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
%h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1')
%legend([h1 h2 h3 h4],'r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0.5, r_{22} = 0.5','r_{11} = 0.5, r_{12} = 0.5, r_{21} = 0, r_{22} = 1','r_{11} = 0.9, r_{12} = 0.1, r_{21} = 0, r_{22} = 1','r_{11} = 0.3, r_{12} = 0.7, r_{21} = 0.7, r_{22} = 0.3')
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig('class1.fig')

%plot the stability regions of class 2 users if p is 0 then the G=(G1,G2)
%is stable
figure(2)
hold on
contour(G_array,G_array,p2(:,:,1,3),[0 threshold],'Color',[0, 0.4470, 0.7410],'linestyle','--','LineWidth',2)
h1 = plot(NaN, ':','Color',[0, 0.4470, 0.7410],'LineWidth',2);
contour(G_array,G_array,p2(:,:,2,3),[0 threshold],'Color',[0.6350, 0.0780, 0.1840],'linestyle','-','LineWidth',2)
h2 = plot(NaN, '--','Color',[0.6350, 0.0780, 0.1840],'LineWidth',2);
%contour(G_array,G_array,p2(:,:,3,3),[0 threshold],'Color',[0.9290, 0.6940, 0.1250],'linestyle',':','LineWidth',2)
%h3 = plot(NaN, '-','Color',[0.9290, 0.6940, 0.1250],'LineWidth',2);
%contour(G_array,G_array,p2(:,:,4,3),[0 threshold],'Color',[0.4660, 0.6740, 0.1880],'linestyle','-.','LineWidth',2)
%h4 = plot(NaN, '-.','Color',[0.4660, 0.6740, 0.1880],'LineWidth',2);
legend([h1 h2],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))], 'AutoUpdate','off')
%legend([h1 h2 h3 h4],['r_{11} = ' sprintf('%4.1f', r11(1))  ', r_{21} = ' sprintf('%4.1f', r21(1))],['r_{11} = ' sprintf('%4.1f', r11(2)) ', r_{21} = ' sprintf('%4.1f', r21(2))],['r_{11} = ' sprintf('%4.1f', r11(3))  ', r_{21} = ' sprintf('%4.1f', r21(3))],['r_{11} = ' sprintf('%4.1f', r11(4))  ', r_{21} = ' sprintf('%4.1f', r21(4))], 'AutoUpdate','off')
xlabel('G_1')
ylabel('G_2')
axis([0 1 0 1])
grid on
savefig('class2.fig')