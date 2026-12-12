% Optional MATLAB plotting script. Run after sar_lic.py.
clear; clc; close all;
root = fileparts(mfilename('fullpath'));
L = readtable(fullfile(root,'sar_results','lic_rd.csv'));
J = readtable(fullfile(root,'sar_results','jpeg_rd.csv'));
L = sortrows(L,'estimated_bpp'); J = sortrows(J,'actual_bpp');
figure('Color','w');
plot(J.actual_bpp,J.psnr_db,'-','LineWidth',1.8); hold on;
plot(L.estimated_bpp,L.psnr_db,'o-','LineWidth',1.8,'MarkerSize',7);
xlabel('Bit rate (bits/pixel)'); ylabel('PSNR (dB)');
title('SAR Image Compression: LIC versus JPEG');
legend('JPEG (file bpp)','LIC (estimated entropy bpp)','Location','best');
grid on; xlim([0 3.2]);
exportgraphics(gcf,fullfile(root,'sar_results','sar_rd_matlab.png'),'Resolution',300);
disp(L);
