@echo off
rem Push this repo to Gitee over SSH.
rem Usage:  push.bat            -> repo name so101-mujoco-sim
rem         push.bat my-name    -> repo name my-name
setlocal
cd /d "%~dp0"

set REPO=%~1
if "%REPO%"=="" set REPO=so101-mujoco-sim

echo Repo : %REPO%
echo Url  : git@gitee.com:wang_sen01/%REPO%.git
echo.

git remote remove origin >nul 2>&1
git remote add origin git@gitee.com:wang_sen01/%REPO%.git
git push -u origin master
if errorlevel 1 (
  echo.
  echo Push failed. Check:
  echo   1^) the repo exists on gitee.com, created EMPTY ^(no README^)
  echo   2^) ssh -T git@gitee.com says "successfully authenticated"
) else (
  echo.
  echo Done. Add your senior as collaborator:
  echo   Repo - Settings - Members - Add member
)
echo.
pause >nul
