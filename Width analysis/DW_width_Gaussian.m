% === Excel 파일에서 데이터 불러오기 ===
[file, path] = uigetfile({'*.xlsx;*.xls', 'Excel Files (*.xlsx, *.xls)'}, 'Select an Excel File');
if isequal(file, 0)
    disp('사용자가 파일을 선택하지 않았습니다.');
    return;
end
filename = fullfile(path, file);
data = readtable(filename);

% === 데이터 전처리 ===
% 데이터가 첫 번째 열(X)과 두 번째 열(Y)에 있다고 가정
x = data{:, 1}; % X축 데이터
y = data{:, 2}; % Y축 데이터

% Gaussian 피팅 모델 설정
gaussEqn = '-a*exp(-((x-b)^2)/(2*c^2))+d'; % Gaussian 함수
startPoints = [min(y), mean(x), std(x),7600]; % 초기 추정값

% 피팅 수행
fitResult = fit(x, y, gaussEqn, 'Start', startPoints);

% 결과 플로팅
figure;
plot(fitResult, x, y, '.'); % 원본 데이터와 피팅 결과
xlabel('Position [nm]');
ylabel('Intensity [a.u.]');
title('Gaussian Fit');
xlim([0,max(x)])
ylim('auto')

a = fitResult.a;
b = fitResult.b;
c = fitResult.c;
d = fitResult.d;

y_half = -a * exp(-0.5)+d; % 최대값의 절반
y_tenth = -a * exp(-log(10)/2)+d; % 최대값의 1/10

% 선 그리기
yline(y_half, '--r', 'Half Maximum');
yline(y_tenth, '--g', 'Tenth Maximum');

legend('Data', 'Gaussian Fit','FWHM','FWTM','Location','north');
grid on;

FWHM = 2 * sqrt(2 * log(2)) * c
FWTM = 2 * sqrt(2 * log(10)) * c