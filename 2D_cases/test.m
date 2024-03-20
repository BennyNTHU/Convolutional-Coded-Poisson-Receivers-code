theta = (0:0.01:pi/2);
f = @(G) G*cos(theta)+G*sin(theta)-2+2.*exp(-(G*cos(theta).*5+G*sin(theta).*2.9796))+(G*cos(theta).*5+G*sin(theta).*2.9796).*exp(-(G*cos(theta).*5+G*sin(theta).*2.9796));
G0 = 1; % Initial guess
sol = fsolve(f, G0); % Solve equation
disp(sol);


clear; close all; clc;

figure(1)
hold on

theta = (0:0.01:pi/2)
f = @(G) G*cos(theta)+G*sin(theta)-2+2.*exp(-(G*cos(theta).*5+G*sin(theta).*2.9796))+(G*cos(theta).*5+G*sin(theta).*2.9796).*exp(-(G*cos(theta).*5+G*sin(theta).*2.9796));
G0 = 1; % Initial guess
sol = fsolve(f, G0); % Solve equation
disp(sol);

for j = 1:1+2/0.01
    G = (j-1)*0.01;
    G1 = G*cos(theta);
    G2 = G*sin(theta);
end
	
fimplicit(f3, [0 1.2 0 1.2], '-k','LineWidth',1)

% Plot settings
xlabel('G_1')
ylabel('G_2')
axis([0 1.2 0 1.2])
grid on