close all;
tic
% Parameters setting

% num_of_class: decide the number of different class of traffic
num_of_class = 2;
num_of_receiver = 2;
% number of stages
L=40;
%smooth window size
w=4;
% number of iteration
itetime=50000;

%class 1 degree distribution x^5 
%class 2 degree distribution 0.5102x^2+0.4898x^4 
deg_dist = gpuArray([0 0 0 0 0 1 0; 0 0 0.5102 0 0.4898 0 0]);
%deg_dist = gpuArray([0 0 0.1 0.781 0 0 0 0 0 0 0 0 0.119; 0 0 0.5 0.28 0 0 0 0 0.22 0 0 0 0]);
%deg_dist = gpuArray([0 0 0 0 0 1 0; 0 0 0 0 0 1 0;]);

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
% the range of G1 and G2
%the array of normalized poisson offered load
G_array = gpuArray(0:delta:1);
%the four routing policy: nonuniform sharing, complete sharing,
%receiver reservation, and nearly complete partitioning. Note that
%r11+r12=1 and r21+r22=1.
r11 = gpuArray([0.5 0.5].'); 
r21 = gpuArray([0.5 0].'); 
F1 = gpuArray([0.5 0.5].'); % The dimension should be same as r11 and r21
%p: the receiver end of a randomly selected edge has not been successfully received
% p1^{(0)}=p2^{(0)}=1. The first two dimensions represents for (G1, G2),
% the third dimension is 4 edge types. The fourth is the dimension for
% stage. However, it is i,possible to store all the stage due to memory
% issue. Hence I only store the stage 1, L/4, and L/2
p1 = gpuArray(ones(length(G_array),length(G_array),length(r11),3));
p2 = gpuArray(ones(length(G_array),length(G_array),length(r11),3));
%the array of the combination of G1 and G2
%[G_1, G_2]=meshgrid(G_array,G_array);

% Iterations
% carry out itetime number of iterations. Note that there are L stages here
% The class, stages and G are all independent. However, due to memory
% issue, we have to break one dimension into loops
parfor G2 = 1:1+1/delta
    g2 = (G2-1)*delta;
    % For fixed G2, consider the value of q_k^i of each G1
    temp_p1 = gpuArray(ones(length(G_array),length(r11),L-w+1)); % The last w-1 stages are punctured; no need to track.
    temp_p2 = gpuArray(ones(length(G_array),length(r11),L-w+1)); % The last w-1 stages are punctured; no need to track.
    for i_7 = 1 : itetime
        %the reduced rho
        temprhomatrix1 = gpuArray(zeros(length(G_array),length(r11),L-w+1)); % The last w-1 stages are punctured; no need to track. 
        temprhomatrix2 = gpuArray(zeros(length(G_array),length(r11),L-w+1));
        lam_p1 = gpuArray(lambda(temp_p1,1,exc_deg_dist));
        lam_p2 = gpuArray(lambda(temp_p2,2,exc_deg_dist));
        for l=1:L-w+1
            for s=max(1,l-w+1):l % Luckily it's punctured! Otherwise how hard would it be...
                
                %the reduced rho of receiver 1
                rho_11_temp = gpuArray(((r11./F1).*repmat(G_array,length(r11),1)).'.*lam_p1*md1/w);
                rho_21_temp = gpuArray(((r21./F1).*repmat(g2, length(r11),length(G_array))).'.*lam_p2*md2/w);
                temprhomatrix1(:,:,l) = temprhomatrix1(:,:,l) + rho_11_temp(:,:,s) + rho_21_temp(:,:,s);
                %the reduced rho of receiver 2
                rho_12_temp = gpuArray((((1-r11)./(1-F1)).*repmat(G_array,length(r11),1)).'.*lam_p1*md1/w);
                rho_22_temp = gpuArray((((1-r21)./(1-F1)).*repmat(g2, length(r11),length(G_array))).'.*lam_p2*md2/w);
                temprhomatrix2(:,:,l) = temprhomatrix2(:,:,l) + rho_12_temp(:,:,s) + rho_22_temp(:,:,s);
            end
        end
        
        %the success prob of receiver end of a randomly selected edge
        P_suc1 = gpuArray(zeros(size(temp_p1)));
        P_suc2 = gpuArray(zeros(size(temp_p2)));
        exp_temprho1 = exp(-temprhomatrix1);
        exp_temprho2 = exp(-temprhomatrix2);
        for l=1:L-w+1
            for s=l:min(l+w-1,L-w+1)
                %the success prob of receiver end of a randomly selected class 1 edge can be successfully received
                P_suc1_temp = gpuArray(r11.'.*exp_temprho1+(1-r11).'.*exp_temprho2);
                P_suc1(:,:,l) = P_suc1(:,:,l) + P_suc1_temp(:,:,s);
                %the success prob of receiver end of a randomly selected class
                %2 edge can be successfully received
                P_suc2_temp = gpuArray(r21.'.*exp_temprho1+(1-r21).'.*exp_temprho2);
                P_suc2(:,:,l) = P_suc2(:,:,l) + P_suc2_temp(:,:,s);
            end
        end
        P_suc1 = (1/w).*P_suc1;
        P_suc2 = (1/w).*P_suc2;

        % judge for convergence
        diff1 = gpuArray(abs(1-P_suc1-temp_p1));
        diff2 = gpuArray(abs(1-P_suc2-temp_p2));
        if (all(diff1(:)<10^-8) && all(diff2(:)<10^-8))
            break
        end
        
        %Update p1 and p2
        temp_p1 =  1-P_suc1;   
        temp_p2 =  1-P_suc2;
    end
    p1(G2,:,:,:) = temp_p1(:,:,[1,L/4,L/2]);
    p2(G2,:,:,:) = temp_p2(:,:,[1,L/4,L/2]);
end
toc

%save data
save('irregular_w=4_L=40.mat')
%load data
load('irregular_w=4_L=40.mat')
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
savefig('class1_irregular_w=4_L=40.fig')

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
savefig('class2_irregular_w=4_L=40.fig')

%plot 3D surface of p1 of policy 1
figure(3)
h = surf(G_array,G_array,p1(:,:,1,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('q_1')
grid on
savefig('policy1_class1_irregular_w=4_L=40_3D.fig')

%plot 3D surface of p2 of policy 1
figure(4)
h = surf(G_array,G_array,p2(:,:,1,3));
set(h,'edgecolor','none')
colorbar
xlabel('G_1')
ylabel('G_2')
zlabel('q_2')
grid on
savefig('policy1_class2_irregular_w=4_L=40_3D.fig')

% function Lam = Lambda(x,class,deg_dist)
%     Lam = 0;
%     for i = 1 : length(deg_dist)
%         % Lambda(x) = p_0*x^0+p_1*x^1+......
%         Lam = Lam + deg_dist(class,i)*x.^(i-1);
%     end
% end
% 1,1,1,length(exc_deg_dist)
function lam = lambda(x,class,exc_deg_dist)
    power_list = gpuArray(reshape(0:length(exc_deg_dist)-1,[1,1,1,length(exc_deg_dist)]));
    reshaped_exc = gpuArray(reshape(exc_deg_dist(class,:),[1,1,1,length(exc_deg_dist)]));
    % sum over the foruth dimension
    lam = sum((repmat(x,[1,1,1,length(exc_deg_dist)]).^power_list).*reshaped_exc,4); 
%     parfor i = 1 : length(exc_deg_dist)
%         % lambda(x) = exc_p_0*x^0+exc_p_1*x^1+......
%         lam = lam + exc_deg_dist(class,i)*x.^(i-1);
%     end
end
